import tempfile
import unittest

import torch
from transformers import TrainingArguments, default_data_collator

from pretrain import GateTrainer
from shiyan2.training import GateTemperature, Shiyan2PretrainConfig, Shiyan2PretrainModel, gate_metrics


class PretrainingTest(unittest.TestCase):
    def test_trainer_accepts_packed_labels_and_restores_backbone(self):
        torch.manual_seed(44)
        torch.set_num_threads(2)
        config = Shiyan2PretrainConfig(backbone={"vocab_size": 64, "width": 32, "intermediate": 48})
        model = Shiyan2PretrainModel(config)
        ids = torch.randint(64, (96,))
        labels = ids.clone()
        labels[[0, 63]] = -100
        row = dict(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels)
        initial_gates = model.backbone.layers[0].gate_bias.detach().clone()
        with tempfile.TemporaryDirectory() as output:
            args = TrainingArguments(output, use_cpu=True, max_steps=2, per_device_train_batch_size=1,
                                     disable_tqdm=True, report_to=[], save_steps=1)
            trainer = GateTrainer(model=model, args=args, train_dataset=[row], eval_dataset=[row],
                                  callbacks=[GateTemperature()], compute_metrics=gate_metrics,
                                  data_collator=default_data_collator)
            batch = next(iter(trainer.get_train_dataloader()))
            torch.testing.assert_close(batch["labels"], labels[None])
            trainer.train()
            metrics = trainer.evaluate()
            self.assertTrue(all(torch.isfinite(torch.tensor(metrics[k])) for k in (
                "eval_soft_lm_loss", "eval_hard_lm_loss", "eval_random_lm_loss")))
            self.assertTrue(0 <= metrics["eval_hard_read_fraction_layer_1"] <= 1)
            self.assertFalse(torch.equal(initial_gates, model.backbone.layers[0].gate_bias))
            restored = Shiyan2PretrainModel.from_pretrained(f"{output}/checkpoint-2", local_files_only=True)
            self.assertEqual(restored.config.gate_temperature, 0.25)
            self.assertEqual(restored.config.pretrain_length, 2048)
            self.assertEqual(restored.backbone.config, model.backbone.config)
            with torch.no_grad():
                torch.testing.assert_close(restored(**batch).logits, model.eval()(**batch).logits, rtol=0, atol=0)
