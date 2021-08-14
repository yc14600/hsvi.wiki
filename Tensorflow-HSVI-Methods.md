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

