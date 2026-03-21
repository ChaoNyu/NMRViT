from torch import optim


def get_optimizer(model, args):
    opt = getattr(args, 'optimizer', 'adamw').lower()
            
    # If some params are not passed, we use the default values based on model name.
    exclude = lambda n, p: p.ndim < 2 or "bn" in n or "ln" in n or "bias" in n or 'logit_scale' in n\
    # exclude params: batchnorm, layernorm, bias, logit_scale (as in CLIP). These params are not regularized with weight decay.
    include = lambda n, p: not exclude(n, p)

    named_parameters = list(model.named_parameters())
    gain_or_bias_params = [p for n, p in named_parameters if exclude(n, p) and p.requires_grad]
    rest_params = [p for n, p in named_parameters if include(n, p) and p.requires_grad]

    if opt == 'adamw':
        optimizer = optim.AdamW(
            [
                {"params": gain_or_bias_params, "weight_decay": 0.},
                {"params": rest_params, "weight_decay": args.weight_decay},
            ],
            lr=args.lr,
            betas=(0.9, 0.98),
            eps=1.0e-8,
        )
    else:
        assert False, f'Unknown optimizer {opt}'

    return optimizer