from typing import *


class ClassifierFreeGuidanceSamplerMixin:
    """
    A mixin class for samplers that apply classifier-free guidance.
    """

    def _inference_model(self, model, x_t, t, cond, neg_cond, cfg_strength, **kwargs):
        pred = super()._inference_model(model, x_t, t, cond, **kwargs)
        neg_pred = super()._inference_model(model, x_t, t, neg_cond, **kwargs)
        return (1 + cfg_strength) * pred - cfg_strength * neg_pred

class DualClassifierFreeGuidanceSamplerMixin:
    """
    Classifier-free guidance for the two-branch samplers, applied to each branch
    of the tuple the dual denoiser returns.
    """

    def _inference_model(self, model, x_t, x_t_skl, t, cond, neg_cond, cfg_strength, **kwargs):
        pred, pred_skl = super()._inference_model(model, x_t, x_t_skl, t, cond, **kwargs)
        neg_pred, neg_pred_skl = super()._inference_model(model, x_t, x_t_skl, t, neg_cond, **kwargs)
        return (
            (1 + cfg_strength) * pred - cfg_strength * neg_pred,
            (1 + cfg_strength) * pred_skl - cfg_strength * neg_pred_skl,
        )
