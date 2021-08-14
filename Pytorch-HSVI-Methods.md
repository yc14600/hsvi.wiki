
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