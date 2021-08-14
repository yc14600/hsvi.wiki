###### update

Update step of parameters in one scope.

```
    Args:
            scope (str): 
                the scope name.
            feed_dict (dict, optional): 
                feed_dict for place holders in the specified scope.
            sess (tf.Session, optional):
                the session that contains the computation graph.

    Returns:
            dict: the update step and loss
```

###### _build_loss_and_gradients

Build loss and gradients for all scopes

```
    Returns:
            tuple: the tuple of losses and gradients
```


###### _build_scope_loss_and_gradients

build loss and gradients for a specific scope.

```
    Args:
            scope (str): the scope name.
            vi_type (str): the typr of inference methods, the supported types are [KLqp, KLqp_analytic, MAP, MLE].
            var_dict (dict): the trainable variables of each scope.
            losses (dict): the built loss of each scope.
            grads_and_vars (dict): the variable gradients of each scope.

    Raises:
            TypeError: raise error when get not-supported vi_type
```

###### _build_reparam_ELBO_and_grads

Build ELBO loss of VI, which relies on reparameterization trick if the KL term is not analytic.

```
    Args:
            scope (str): the scope name
            var_list (list): the trainable variables in a specific scope
            vi_type (str): the type of VI, can be [KLqp, KLqp_analytic]. KLqp uses reparameterization trick for computing the KL term, KLqp_analytic uses the analytic form for computing the KL term.

    Raises:
            TypeError: raise error for qz that is not a random variable.

    Returns:
            tuple: a tuple of loss and gradients for a specific scope
```

###### _build_MAP_MLE_and_grads

Build MAP or MLE loss.

```
    Args:
            scope (str): the scope name.
            var_list (list): the list of trainable variables in a specific scope.
            vi_type (str): the type of inference methods, can be ['MAP','MLE'].

    Returns:
            tuple: a tuple of loss and gradients for a specific scope
```

###### _config_optimizer
 
Config default optimizer in a specified scope, which is Adam with learning_rate=0.01 and decay is stair case (1000,0.9).

```
    Args:
            scope (str): the scope name
```

