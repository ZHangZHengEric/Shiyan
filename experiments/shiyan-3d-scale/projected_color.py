"""Use photo color where inferred pose and reconstructed visibility agree."""

from dataclasses import dataclass, replace

import torch
from torch.nn import functional as F

from refine_appearance import display_rgb
from shape_codec import sample_volume_logits
from shiyan.three_d.camera import (
    camera_frame,
    camera_origins,
    project_points_with_depth,
)
from silhouette_refinement import (
    camera_pool,
    fit_silhouette_poses,
    mask_coordinates,
    observed_masks,
)


@dataclass(frozen=True)
class PhotoProjectionEvidence:
    color: torch.Tensor
    depth: torch.Tensor
    confidence: torch.Tensor


@dataclass(frozen=True)
class ProjectedView:
    image: torch.Tensor
    camera: torch.Tensor
    scale: torch.Tensor
    shift: torch.Tensor
    depth: torch.Tensor
    foreground: torch.Tensor
    gain: torch.Tensor
    trust: float
    lighting: torch.Tensor | None = None
    source_index: int = -1
    renderer_light: bool = False
    photo_evidence: PhotoProjectionEvidence | None = None
    depth_offset: torch.Tensor | None = None
    depth_tolerance: torch.Tensor | None = None
    pose_shortlist: torch.Tensor | None = None
    eligible_poses: torch.Tensor | None = None
    ranking_features: torch.Tensor | None = None


def linear_rgb(srgb):
    return torch.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055).pow(2.4))


def volume_normals(volume, points):
    steps = torch.eye(3, device=points.device, dtype=points.dtype) * 0.04
    on_each_side = points[:, None] + torch.cat((steps, -steps))
    logits = sample_volume_logits(volume, on_each_side.reshape(1, -1, 3))
    positive, negative = logits.reshape(-1, 6).chunk(2, dim=-1)
    return F.normalize(negative - positive, dim=-1)


def remove_light(rgb, normals, coefficients):
    shade = (coefficients[0] + normals @ coefficients[1:]).clamp(0.28, 1.6)
    return display_rgb((linear_rgb(rgb) / shade[:, None]).clamp(0, 1))


def remove_renderer_light(rgb, normals, points, camera, material):
    origin, forward, _, up = camera_frame(camera)
    light = F.normalize(-forward + 0.45 * up, dim=-1)
    ray = points - origin
    ray = ray / (ray * forward).sum(dim=-1, keepdim=True).clamp_min(1e-4)
    halfway = F.normalize(light - ray, dim=-1)
    roughness, metallic = material[:, 3:5].unbind(dim=-1)
    diffuse = 0.35 + (normals * light).sum(dim=-1).clamp(0, 1) * (
        0.75 - 0.35 * metallic
    )
    gloss = (normals * halfway).sum(dim=-1).clamp(0, 1).pow(2 + 62 * (1 - roughness))
    specular = gloss * (0.05 + 0.30 * metallic)
    return display_rgb(
        ((linear_rgb(rgb) - specular[:, None]) / diffuse[:, None]).clamp(0, 1)
    )


def fit_lighting(prior, observed, normals, exposure):
    reliable = (
        (prior.mean(dim=-1) >= 0.17)
        & (observed.amax(dim=-1) < 0.98)
        & (observed.mean(dim=-1) >= 0.09)
        & (normals.square().sum(dim=-1) > 0.8)
    )
    if reliable.sum() < 80:
        return None
    prior, observed, normals = prior[reliable], observed[reliable], normals[reliable]
    ratios = (linear_rgb(observed).sum(dim=-1) / linear_rgb(prior).sum(dim=-1)).clamp(
        0.28, 1.6
    )
    design = torch.cat((torch.ones_like(ratios[:, None]), normals), dim=-1)
    train, target = design[1::2], ratios[1::2]
    center = target.median()
    anchor = torch.cat((center[None], center.new_zeros(3)))
    ridge = torch.diag(center.new_tensor([0.01, 0.045, 0.045, 0.045])) * len(train)
    weights = torch.ones_like(target)
    for _ in range(3):
        weighted = train.T * weights
        estimate = torch.linalg.solve(
            weighted @ train + ridge, weighted @ target + ridge @ anchor
        )
        weights = 0.18 / (train @ estimate - target).abs().clamp_min(0.18)
    raw = (observed[::2] * exposure).clamp(0, 1)
    corrected = remove_light(observed[::2], normals[::2], estimate)
    expected = prior[::2]
    improvement = (raw - expected).abs().mean() - (corrected - expected).abs().mean()
    if improvement >= 0.007 and estimate[1:].norm() >= 0.07:
        return estimate
    return None


def surface_cloud(volume, side=48):
    occupied = (
        F.interpolate(volume, size=(side,) * 3, mode="trilinear", align_corners=True)
        > 0
    )
    interior = F.max_pool3d((~occupied).float(), 3, stride=1, padding=1) == 0
    boundary = torch.where((occupied & ~interior)[0, 0])
    return torch.stack(boundary, dim=-1).to(volume.dtype) * (2 / (side - 1)) - 1


def project_for_texture(points, cameras, scale, shift):
    grid, depth = project_points_with_depth(points[None], cameras[None])
    return grid[0] * scale[:, None] + shift[:, None], depth[0]


def texture_visibility(points, cameras, scale, shift, mask, depth_buffer=None):
    grid, depth = project_for_texture(points, cameras, scale, shift)
    pixels, visible = mask_coordinates(grid, mask.shape[-1])
    in_front = visible & (depth > 0) & mask.flatten()[pixels]
    if depth_buffer is None:
        depth_buffer = depth.new_full((len(cameras), mask.numel()), torch.inf)
        depth_buffer.scatter_reduce_(
            1, pixels, depth.masked_fill(~in_front, torch.inf), reduce="amin"
        )
    nearest = depth_buffer.gather(1, pixels)
    supported = in_front & ((depth - nearest).abs() <= 0.09)
    return grid, supported, depth_buffer


def sample_photo(image, grid):
    return F.grid_sample(
        image[None].expand(len(grid), -1, -1, -1),
        grid[:, :, None],
        align_corners=False,
    )[..., 0].transpose(1, 2)


def sample_depth_evidence(points, cameras, grid, evidence):
    _, forward, _, _ = camera_frame(cameras)
    target = cameras[:, 4:7].clamp(-0.3, 0.3)
    point_depth = ((points[None] - target[:, None]) * forward[:, None]).sum(dim=-1)
    samples = sample_photo(torch.cat((evidence.depth, evidence.confidence)), grid)
    return point_depth - samples[..., 0], samples[..., 1]


def camera_direction_confidence(cameras, direction_distribution):
    directions, probabilities = direction_distribution
    candidate_directions = F.normalize(camera_origins(cameras), dim=-1)
    similarities = (candidate_directions @ directions.T).clamp(-1, 1)
    kernel = ((similarities - 1) * 12).exp()
    likelihood = kernel @ probabilities
    # A diffuse distribution adds little preference among the candidates.
    uniform = kernel.mean(dim=-1)
    return ((likelihood - uniform) / likelihood.max().clamp_min(1e-6)).clamp(0, 1)


def fit_color_view(
    support,
    colors,
    image,
    silhouette,
    cameras,
    normals=None,
    renderer_material=None,
    photo_evidence=None,
    direction_distribution=None,
    keep_alternatives=False,
    collect_ranking_features=False,
):
    direction_confidence = (
        None
        if direction_distribution is None
        else camera_direction_confidence(cameras, direction_distribution)
    )
    candidates, scale, shift, score = fit_silhouette_poses(
        support, silhouette, cameras, direction_confidence
    )
    if not len(candidates) or score < 0.60:
        return ()
    foreground = 1 - F.max_pool2d(
        (~silhouette)[None, None].float(), 3, stride=1, padding=1
    )
    foreground = foreground[0, 0] > 0.5
    grid, supported, depth = texture_visibility(
        support, candidates, scale, shift, foreground
    )
    if collect_ranking_features:
        indices, valid = mask_coordinates(grid, silhouette.shape[0])
        masks = grid.new_zeros((len(candidates), silhouette.numel()))
        masks.scatter_reduce_(1, indices, valid.to(masks.dtype), reduce="amax")
        masks = F.max_pool2d(
            masks.view(-1, 1, *silhouette.shape), 3, stride=1, padding=1
        )[:, 0].bool()
        overlap = (masks & silhouette).sum(dim=(1, 2)) / (masks | silhouette).sum(
            dim=(1, 2)
        ).clamp_min(1)
    rgb = sample_photo(image, grid)
    depth_delta = confidence = None
    if photo_evidence is not None:
        rgb = sample_photo(photo_evidence.color, grid)
        depth_delta, confidence = sample_depth_evidence(
            support, candidates, grid, photo_evidence
        )
    gain = []
    errors = []
    depth_fits = []
    rankings = []
    features = []
    direction_rank = (
        None
        if direction_distribution is None
        else camera_direction_confidence(candidates, direction_distribution)
    )
    for candidate, (pixels, mask) in enumerate(zip(rgb, supported, strict=True)):
        offset = tolerance = None
        depth_penalty = colors.new_zeros(())
        if confidence is not None:
            mask = mask & (confidence[candidate] >= 0.55)
            if mask.sum() >= 48:
                delta = depth_delta[candidate, mask]
                # Fit a depth offset to absorb the coarse pose's translation error.
                offset = delta.median()
                deviation = (delta - offset).abs().median()
                tolerance = (2 * deviation).clamp(0.06, 0.20)
                depth_penalty = 0.35 * deviation
        if mask.sum() < 48:
            gain.append(colors.new_tensor(1.0))
            errors.append(colors.new_tensor(1.0))
            rankings.append(errors[-1])
            depth_fits.append((None, None))
            features.append(None)
            continue
        prior, observed = colors[mask], pixels[mask]
        exposure = colors.new_ones(())
        if photo_evidence is None:
            exposure = (
                (prior.mean(dim=-1) / observed.mean(dim=-1).clamp_min(0.05))
                .median()
                .clamp(0.7, 1.45)
            )
        estimate = (observed * exposure).clamp(0, 1)
        if renderer_material is not None:
            estimate = remove_renderer_light(
                observed,
                normals[mask],
                support[mask],
                candidates[candidate : candidate + 1],
                renderer_material[mask],
            )
        error = (prior - estimate).abs().mean()
        gain.append(exposure)
        errors.append(error)
        pose_bonus = 0 if direction_rank is None else 0.08 * direction_rank[candidate]
        rankings.append(error + depth_penalty - pose_bonus)
        depth_fits.append((offset, tolerance))
        if collect_ranking_features:
            features.append(
                torch.stack(
                    (
                        overlap[candidate],
                        error,
                        (prior - estimate).abs().mean(dim=-1).median(),
                        mask.float().mean(),
                        depth_penalty,
                        offset.abs() if offset is not None else error.new_zeros(()),
                        direction_rank[candidate]
                        if direction_rank is not None
                        else error.new_zeros(()),
                        candidates[candidate, 2],
                    )
                )
            )
    winner = int(torch.stack(rankings).argmin())
    if float(errors[winner]) >= 0.18:
        return ()
    eligible = candidates[torch.stack(errors) < 0.18]

    def option(index):
        residual = float(errors[index])
        lighting = None
        if normals is not None and renderer_material is None:
            mask = supported[index]
            lighting = fit_lighting(
                colors[mask], rgb[index, mask], normals[mask], gain[index]
            )
        view = ProjectedView(
            image if photo_evidence is None else photo_evidence.color,
            candidates[index : index + 1],
            scale[index : index + 1],
            shift[index : index + 1],
            depth[index : index + 1],
            foreground,
            gain[index],
            (score - 0.5) * (1 - residual / 0.18),
            lighting,
            renderer_light=renderer_material is not None,
            photo_evidence=photo_evidence,
            depth_offset=depth_fits[index][0],
            depth_tolerance=depth_fits[index][1],
            pose_shortlist=candidates,
            eligible_poses=eligible,
            ranking_features=features[index] if collect_ranking_features else None,
        )
        return view, rankings[index]

    if not keep_alternatives:
        return (option(winner),)
    indices = torch.stack(rankings).argsort().tolist()
    return tuple(option(index) for index in indices if float(errors[index]) < 0.18)


def choose_related_views(options, relation_probabilities):
    """Choose the lowest-cost pose combination for at most eight photos."""
    if len(options) < 2 or not relation_probabilities:
        return [choices[0][0] for choices in options]
    device = options[0][0][0].camera.device
    combinations = torch.cartesian_prod(
        *(torch.arange(len(choices), device=device) for choices in options)
    )
    costs = torch.stack(
        [
            torch.stack([cost for _, cost in choices])[indices]
            for choices, indices in zip(options, combinations.T, strict=True)
        ]
    ).mean(dim=0)
    directions = [
        F.normalize(
            camera_origins(torch.cat([view.camera for view, _ in choices])), dim=-1
        )
        for choices in options
    ]
    relational = costs.new_zeros(costs.shape)
    weight = 0.0
    for i, left in enumerate(options):
        for j in range(i + 1, len(options)):
            left_index = left[0][0].source_index
            right_index = options[j][0][0].source_index
            distribution = relation_probabilities.get((left_index, right_index))
            if distribution is None:
                continue
            angles = (directions[i] @ directions[j].T).clamp(-1, 1).acos()
            position = angles / torch.pi * (len(distribution) - 1)
            floor = position.floor().long().clamp(max=len(distribution) - 2)
            probability = torch.lerp(
                distribution[floor],
                distribution[floor + 1],
                (position - floor).clamp(0, 1),
            )
            pair_cost = -torch.log((probability / distribution.max()).clamp_min(0.05))
            relational += pair_cost[combinations[:, i], combinations[:, j]]
            weight += 1
    winner = combinations[
        (costs + 0.035 * relational / max(weight, 1)).argmin()
    ].tolist()
    return [choices[index][0] for choices, index in zip(options, winner, strict=True)]


def paired_color_cost(left, right):
    left_rgb, left_valid = left
    right_rgb, right_valid = right
    shared = left_valid[:, None] & right_valid[None, :]
    count = shared.sum(dim=-1)
    delta = (left_rgb[:, None] - right_rgb[None, :]).abs().mean(dim=-1).clamp(max=0.25)
    observed = (delta * shared).sum(dim=-1) / count.clamp_min(1)
    enough = count >= 24
    if not enough.any():
        return torch.zeros_like(observed)
    center = observed[enough].median()
    # Low overlap gives little evidence for changing an existing pose.
    return (observed - center) * (count / (count + 48)) * enough


def choose_color_consistent_views(options, support):
    if len(options) < 2:
        return [choices[0][0] for choices in options]
    device = support.device
    combinations = torch.cartesian_prod(
        *(torch.arange(len(choices), device=device) for choices in options)
    )
    costs = torch.stack(
        [
            torch.stack([cost for _, cost in choices])[indices]
            for choices, indices in zip(options, combinations.T, strict=True)
        ]
    ).mean(dim=0)
    observed = []
    for choices in options:
        colors, visibility = [], []
        for view, _ in choices:
            grid, visible, _ = texture_visibility(
                support,
                view.camera,
                view.scale,
                view.shift,
                view.foreground,
                view.depth,
            )
            delta, confidence = sample_depth_evidence(
                support, view.camera, grid, view.photo_evidence
            )
            valid = (
                visible
                & (confidence >= 0.55)
                & ((delta - view.depth_offset).abs() <= view.depth_tolerance)
            )
            colors.append(sample_photo(view.image, grid)[0])
            visibility.append(valid[0])
        observed.append((torch.stack(colors), torch.stack(visibility)))
    consistency = costs.new_zeros(costs.shape)
    for i, left in enumerate(observed):
        for j in range(i + 1, len(observed)):
            agreement = paired_color_cost(left, observed[j])
            consistency += agreement[combinations[:, i], combinations[:, j]]
    pairs = len(observed) * (len(observed) - 1) // 2
    winner = combinations[(costs + 0.60 * consistency / pairs).argmin()].tolist()
    return [choices[index][0] for choices, index in zip(options, winner, strict=True)]


@torch.inference_mode()
def prepare_projected_colors(
    model,
    field,
    images,
    present,
    delight=False,
    directions=None,
    albedo=None,
    direction_proposals=None,
    renderer_light=False,
    photo_evidence=None,
    direction_distribution=None,
    relation_probabilities=None,
    candidate_observer=None,
    candidate_ranker=None,
    color_agreement=False,
):
    if len(images) != 1:
        raise ValueError("photo projection expects one object at a time")
    if color_agreement and (
        photo_evidence is None
        or albedo is not None
        or renderer_light
        or relation_probabilities is not None
        or candidate_ranker is not None
    ):
        raise ValueError(
            "color agreement requires unlit photo depth evidence and individual pose priors"
        )
    support = surface_cloud(field.volume)
    if len(support) < 48:
        return ()
    source_indices = torch.where(present[0])[0].tolist()
    photos = images[0, present[0]]
    masks, reliable = observed_masks(photos)
    photos = (photos + 1) * 0.5
    if not reliable.any():
        return ()
    surface_material = model.material(field, support[None])[0]
    colors = display_rgb(surface_material[:, :3])
    normals = (
        volume_normals(field.volume, support) if delight or renderer_light else None
    )
    cameras = camera_pool(support.device)
    options = []
    for index in torch.where(reliable)[0].tolist():
        source_index = source_indices[index]
        candidates = cameras
        if directions is not None:
            candidates = directions[source_index : source_index + 1]
        elif direction_proposals is not None:
            candidates = torch.cat((cameras, direction_proposals[source_index]))
        choices = fit_color_view(
            support,
            colors,
            photos[index],
            masks[index],
            candidates,
            normals,
            surface_material if renderer_light else None,
            None if photo_evidence is None else photo_evidence[index],
            None
            if direction_distribution is None
            else (direction_distribution[0], direction_distribution[1][source_index]),
            keep_alternatives=(
                relation_probabilities is not None
                or candidate_observer is not None
                or candidate_ranker is not None
                or color_agreement
            ),
            collect_ranking_features=candidate_observer is not None
            or candidate_ranker is not None,
        )
        selected = []
        for chosen, cost in choices:
            if albedo is not None:
                chosen = replace(
                    chosen,
                    image=albedo[index],
                    gain=chosen.gain.new_ones(()),
                    lighting=None,
                )
            selected.append((replace(chosen, source_index=source_index), cost))
        if selected:
            options.append(selected)
    if candidate_observer is not None:
        candidate_observer(options)
    if candidate_ranker is not None:
        for group in options:
            features = torch.stack([view.ranking_features for view, _ in group])
            scores = candidate_ranker(features).flatten()
            index = int(scores.argmax())
            group.insert(0, group.pop(index))
    if color_agreement:
        return tuple(choose_color_consistent_views(options, support))
    return tuple(choose_related_views(options, relation_probabilities))


def blend_consistent_photo_pairs(prior, mixed, observations, support, cameras):
    """Allow independent, agreeing photos to correct a locally inaccurate prior."""
    directions = F.normalize(camera_origins(cameras), dim=-1)
    candidates = torch.triu(directions @ directions.T < 0.94, diagonal=1)
    pairs = candidates.nonzero().tolist()
    best_color = prior
    best_weight = prior.new_zeros((len(prior), 1))
    for left, right in pairs:
        first, second = observations[left], observations[right]
        first_weight, second_weight = support[left], support[right]
        difference = (first - second).abs().mean(dim=-1, keepdim=True)
        weight_sum = first_weight + second_weight
        color = (first * first_weight + second * second_weight) / weight_sum.clamp_min(
            1e-6
        )
        different_from_prior = (color - prior).abs().mean(dim=-1, keepdim=True) > 0.12
        pair_weight = torch.minimum(first_weight, second_weight)
        confidence = (
            pair_weight
            * (pair_weight >= 0.10)
            * (1 - difference / 0.08).clamp_min(0)
            * different_from_prior
        )
        improve = confidence > best_weight
        best_color = torch.where(improve, color, best_color)
        best_weight = torch.maximum(best_weight, confidence)
    return mixed.lerp(best_color, best_weight.clamp(max=0.45))


def blend_projected_colors(
    material,
    points,
    views,
    volume=None,
    *,
    use_photo_consensus=False,
    return_evidence=False,
    return_raw_observations=False,
    surface_visibility=None,
):
    if not views:
        if return_raw_observations:
            points_per_asset = material.shape[1]
            return (
                material.new_empty((0, points_per_asset, 3)),
                material.new_empty((0, points_per_asset, 1)),
            )
        if return_evidence:
            return display_rgb(material[0, :, :3]), material.new_zeros(
                (material.shape[1], 1)
            )
        return material
    prior = display_rgb(material[0, :, :3])
    evidence = torch.zeros_like(prior)
    weight_sum = prior.new_zeros((len(prior), 1))
    observations, support, cameras = [], [], []
    needs_normals = any(
        view.lighting is not None or view.renderer_light for view in views
    )
    normals = volume_normals(volume, points[0]) if needs_normals else None
    if surface_visibility is not None and surface_visibility.shape != (
        len(views),
        len(prior),
    ):
        raise ValueError("Expected one surface visibility mask per view")
    for index, view in enumerate(views):
        if surface_visibility is None:
            grid, visible, _ = texture_visibility(
                points[0],
                view.camera,
                view.scale,
                view.shift,
                view.foreground,
                view.depth,
            )
        else:
            grid, depth = project_for_texture(
                points[0], view.camera, view.scale, view.shift
            )
            pixels, in_view = mask_coordinates(grid, view.foreground.shape[-1])
            visible = in_view & (depth > 0) & view.foreground.flatten()[pixels]
            visible &= surface_visibility[index : index + 1]
        observed = sample_photo(view.image, grid)[0]
        if view.renderer_light:
            observed = remove_renderer_light(
                observed, normals, points[0], view.camera, material[0]
            )
        elif view.lighting is None:
            observed = (observed * view.gain).clamp(0, 1)
        else:
            observed = remove_light(observed, normals, view.lighting)
        residual = (observed - prior).abs().mean(dim=-1)
        visibility_weight = visible[0, :, None] * view.trust
        weight = visibility_weight * (1 - residual[:, None] / 0.3).clamp_min(0)
        if view.photo_evidence is not None:
            depth_delta, confidence = sample_depth_evidence(
                points[0], view.camera, grid, view.photo_evidence
            )
            depth_weight = (
                1 - (depth_delta[0] - view.depth_offset).abs() / view.depth_tolerance
            ).clamp_min(0)
            depth_support = (confidence[0] * (confidence[0] >= 0.55) * depth_weight)[
                :, None
            ]
            weight = weight * depth_support
            visibility_weight = visibility_weight * depth_support
        if use_photo_consensus or return_raw_observations:
            observations.append(observed)
            support.append(visibility_weight)
            if use_photo_consensus:
                cameras.append(view.camera)
        evidence += observed * weight
        weight_sum += weight
    if return_raw_observations:
        return torch.stack(observations), torch.stack(support)
    estimate = evidence / weight_sum.clamp_min(1e-6)
    if return_evidence:
        return estimate, weight_sum
    mixed = prior.lerp(estimate, (0.45 * weight_sum).clamp(max=0.45))
    if len(observations) > 1:
        rescued = blend_consistent_photo_pairs(
            prior, mixed, observations, support, torch.cat(cameras)
        )
        rescued_change = (rescued != mixed).any(dim=-1, keepdim=True)
        mixed = rescued
    else:
        rescued_change = False
    linear = linear_rgb(mixed)
    linear = torch.where((weight_sum > 0) | rescued_change, linear, material[0, :, :3])
    return torch.cat((linear[None], material[..., 3:]), dim=-1)
