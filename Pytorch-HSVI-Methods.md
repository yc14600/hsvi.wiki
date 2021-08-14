###### update

Update step of parameters in one scope.

```
    Args:
            scope (str): 
                the scope name.
            retain_graph (bool, optional): 
                whether or not to retain the graph after computing gradients each time. 
                Defaults to False.

    Returns:
            scalar: computed loss at the step
```

###### _build_loss

Build loss for all scopes.

```
    Returns:
            dict: the key is scope name, the value is the loss function for the scope.
```


###### _build_scope_loss

Build loss for a specified scope.

```
    Args:
            scope (str): a specified scope
            losses (dict): the dict of loss functions

    Raises:
            TypeError: Not supported VI type.
```

###### _build_reparam_ELBO

Loss function of ELBO of VI, which relies on reparameterization trick if the KL term is not analytic. The analytic function kl_divergence would require customized implementation according to the specific distribution family of qz and z.

```
    Args:
            data (dict): 
                observations in this scope, including the random variable that represents the data (px) and observered samples (qx), e.g. {px:qx}.
            latent_vars (dict): 
                latent random variables in this scope, including the prior (pz) and posterior (qz), e.g. {pz:qz,pw:qw}.
            vi_type (type):
                vi_type applied in this scope.
            train_size (int, optional): 
                training size of observations, it's used to reweight the KL term in VI when scale of observations is 1. 
                Defaults to 1000.
            extra_loss (scalar, optional): 
                other losses in this scope, it's used to add custmoized losses other than the usual loss of VI, MAP, or MLE. 
                Defaults to 0.
            scale (dict, optional): 
                scale of observations in each scope, if not specified then it is 1, e.g. {qx:5.}  
                Defaults to {}.
    Returns:
            scalar: final loss
```

###### _build_MAP_MLE

Build loss function of MAP or MLE loss.

```
    Args:
            data (dict): 
                observations in this scope, including the random variable that represents the data (px) and observered samples (qx), e.g. {px:qx}.
            latent_vars (dict): 
                latent random variables in this scope, including the prior (pz) and posterior (qz), e.g. {pz:qz,pw:qw}.
            vi_type (type):
                vi_type applied in this scope.
            extra_loss (scalar, optional): 
                other losses in this scope, it's used to add customized losses other than the usual loss of VI, MAP, or MLE. 
                Defaults to 0.
    Returns:
            scalar: final loss
```

###### _config_optimizer

Config default optimizer for a specified scope.

```
    Args:
            scope (str): the scope name.
```

