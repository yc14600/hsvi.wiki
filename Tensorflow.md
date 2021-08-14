### The API introduction of the tensorflow version. 

#### Hierarchy_SVI ([Source](https://github.com/yc14600/hsvi/hsvi/tensorflow/hsvi.py))

   * [**Functions**](#Functions)
   * [**Attributes**](#Attributes)


##### Functions
```
[__init__](https://github.com/yc14600/hsvi/wiki/Tensorflow-API-init) 
```
Create an instance of Hierarchy_SVI. All the arguments are optional because they may need to be specified in different context according the model.

```
       Args:
            latent_vars (dict, optional): 
                latent random variables in each scope, including the prior (pz) and posterior (qz), e.g. {'global':{pz:qz,pw:qw}}. 
                Defaults to {}.
            data (dict, optional): 
                observations in each scope, including the random variable that represents the data (px) and observered samples (qx), e.g. {'global':{px:qx}}. 
                Defaults to {}.
            scale (dict, optional): 
                scale of observations in each scope, if not specified then it is 1 in all scopes. 
                Defaults to {}.
            optimizer (dict, optional): 
                optimizer in each scope, if not specified, an Adam optimizer will be configured for each scope.
                Defaults to {}.
            vi_types (dict, optional): 
                the type of inference methods in each scope, the supported types are [KLqp, KLqp_analytic, MAP, MLE], e.g. {'global':'KLqp'}. If not specified, it is set to KLqp in a scope. 
                Defaults to {}.
            train_size (int, optional): 
                training size of observations, it's used to reweight the KL term in VI when scale of observations is 1. 
                Defaults to 1000.
            extra_loss (dict, optional): 
                other losses in each scope, it's used to add custmoized losses other than the usual loss of VI, MAP, or MLE. 
                Defaults to {}.
        
```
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


