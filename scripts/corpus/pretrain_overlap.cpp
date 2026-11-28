#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace {
using Hashes = std::vector<uint64_t>;
constexpr uint64_t bloom_mask = (1 << 20) - 1;
std::array<uint8_t, bloom_mask + 1> bloom{};
std::unordered_map<uint64_t, std::vector<size_t>> anchors;
std::vector<Hashes> validation;

uint64_t shingle(const uint16_t* ids) {
    uint64_t value = 0;
    for (int i = 0; i < 5; ++i) value = value * 65599 + ids[i] + 1;
    value ^= value >> 30;
    value *= UINT64_C(0xbf58476d1ce4e5b9);
    value ^= value >> 27;
    return value * UINT64_C(0x94d049bb133111eb) ^ (value >> 31);
}

Hashes signature(const uint16_t* ids, size_t count) {
    Hashes result;
    for (size_t i = 0; i + 5 <= count; ++i) result.push_back(shingle(ids + i));
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}
}  // namespace

extern "C" void add_validation(const uint16_t* ids, size_t count) {
    auto values = signature(ids, count);
    for (size_t i = 0; i < std::min<size_t>(24, values.size()); ++i) {
        const auto hash = values[i];
        bloom[hash & bloom_mask] = 1;
        anchors[hash].push_back(validation.size());
    }
    validation.push_back(std::move(values));
}

extern "C" bool overlaps_validation(const uint16_t* ids, size_t count) {
    std::vector<size_t> candidates;
    for (size_t i = 0; i + 5 <= count; ++i) {
        const auto hash = shingle(ids + i);
        if (!bloom[hash & bloom_mask]) continue;
        const auto found = anchors.find(hash);
        if (found != anchors.end()) {
            candidates.insert(candidates.end(), found->second.begin(), found->second.end());
        }
    }
    if (candidates.empty()) return false;
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    const auto values = signature(ids, count);
    for (const auto index : candidates) {
        const auto& other = validation[index];
        if (10 * std::min(values.size(), other.size()) < 9 * std::max(values.size(), other.size())) continue;
        size_t common = 0;
        auto a = values.begin();
        auto b = other.begin();
        while (a != values.end() && b != other.end()) {
            if (*a == *b) {
                ++a;
                ++b;
                ++common;
            } else if (*a < *b) {
                ++a;
            } else {
                ++b;
            }
        }
        if (10 * common >= 9 * (values.size() + other.size() - common)) return true;
    }
    return false;
}
