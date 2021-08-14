### The API introduction of the tensorflow version. 

#### Hierarchy_SVI ([Source](https://github.com/yc14600/hsvi/hsvi/tensorflow/hsvi.py))

   * [**Functions**](#Functions)
   * [**Attributes**](#Attributes)


##### Functions

  [__init__](https://github.com/yc14600/hsvi/wiki/Tensorflow-API-init) 
  [build_scope_loss_and_gradients](https://github.com/yc14600/hsvi/wiki/Tensorflow-API-build-scope)

```
build_scope_loss_and_gradients
```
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


##### Attributes


