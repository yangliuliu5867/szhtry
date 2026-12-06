import subprocess
import sys

import torch

from dima.eval.infer import load_visual_checkpoint, predict
from dima.synthetic import synthetic_batch
from dima.train import train_two_stages


def test_joint_checkpoint_cold_start_and_phase_losses(config, tmp_path):
    config["train"]["phase1_steps"] = config["train"]["phase2_steps"] = 1
    checkpoint = tmp_path / "joint.pt"
    logs = []

    def batches(size, step, device):
        return synthetic_batch(config["vision"], size, 20 + step, device)

    model = train_two_stages(config, batches, checkpoint, log=logs.append)
    assert '"distill"' not in logs[0] and '"distill"' in logs[1]
    payload = torch.load(checkpoint, weights_only=True)
    assert payload["teacher"]
    visual, loaded_config = load_visual_checkpoint(checkpoint)
    assert loaded_config == config["vision"]
    sample = batches(2, 6, "cpu")
    torch.testing.assert_close(predict(visual, sample.images), predict(model.visual.eval(), sample.images))

    # Prove an inaccessible teacher backend is irrelevant to cold-start loading.
    payload["config"]["teacher"]["backend"] = "missing_teacher"
    torch.save(payload, checkpoint)
    process = subprocess.run([sys.executable, "-c", """
import sys
from dima.eval.infer import main
main([sys.argv[1]])
assert 'dima.language' not in sys.modules
assert 'transformers' not in sys.modules
""", str(checkpoint)], check=True, capture_output=True, text=True)
    assert '"teacher_loaded": false' in process.stdout
    assert '"standardized"' in process.stdout and '"vad"' in process.stdout
