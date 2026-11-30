from .cg_params import gamma_paper, gamma_classical, inner_products, RULES
from .coba import CoBA
from .acoba import ACoBA

__all__ = ["CoBA", "ACoBA", "gamma_paper", "gamma_classical", "inner_products", "RULES",
           "make_optimizer"]


def make_optimizer(name, params, lr, **kw):
    """Factory used by all experiment scripts.

    name: AdaGrad | RMSProp | Adam | AMSGrad | CoBA-<RULE> | ACoBA-<RULE>
    """
    import torch
    if name == "AdaGrad":
        return torch.optim.Adagrad(params, lr=lr)
    if name == "RMSProp":
        return torch.optim.RMSprop(params, lr=lr)
    if name == "Adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "AMSGrad":
        return torch.optim.Adam(params, lr=lr, amsgrad=True)
    if name.startswith("CoBA-"):
        return CoBA(params, lr=lr, cg_rule=name.split("-")[1], **kw)
    if name.startswith("ACoBA-"):
        return ACoBA(params, lr=lr, cg_rule=name.split("-")[1], **kw)
    raise ValueError(name)
