import torch

from happy_cows.losses import IntegralLoss


def test_integral_loss_aggregates_tiles_by_image():
    criterion = IntegralLoss(lambda_total=1.0, lambda_dead=0.0)
    tile_predictions = torch.tensor(
        [[1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [2.0, 1.0, 4.0]],
        requires_grad=True,
    )
    image_ids = torch.tensor([0, 0, 1])
    image_totals = torch.tensor(
        [[4.0, 4.0, 4.0], [4.0, 4.0, 4.0], [2.0, 1.0, 4.0]]
    )
    dead_logits = torch.zeros(3)
    dead_labels = torch.zeros(3)

    loss, total_loss, _ = criterion(
        tile_predictions, dead_logits, image_totals, dead_labels, image_ids
    )

    assert torch.allclose(total_loss, torch.tensor(0.0))
    assert torch.allclose(loss, torch.tensor(0.0))
    loss.backward()
    assert tile_predictions.grad is not None


def test_integral_loss_is_finite_for_zero_biomass():
    criterion = IntegralLoss()
    predictions = torch.zeros((2, 3), requires_grad=True)
    totals = torch.zeros((2, 3))
    loss, _, _ = criterion(
        predictions,
        torch.zeros(2),
        totals,
        torch.zeros(2),
        torch.tensor([0, 0]),
    )
    assert torch.isfinite(loss)
