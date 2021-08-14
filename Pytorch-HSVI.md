### API of Pytorch version 

#### Hierarchy_SVI(latent_vars={},data={},var_dict={},scale={},optimizer={},vi_types={},train_size=1000, extra_loss={},learning_rate={}, *args, **kwargs) ([Source](https://github.com/yc14600/hsvi/hsvi/pytorch/hsvi.py))

   * [**Parameters**](#Parameters) 
   * [**Methods**](#Methods)
   * [**Attributes**](#Attributes)


##### Parameters

```
        latent_vars (dict, optional): 
                latent random variables in each scope, including the prior (pz) and posterior (qz), e.g. {'global':{pz:qz,pw:qw}}. 
                Defaults to {}.
        data (dict, optional): 
                observations in each scope, including the random variable that represents the data (px) and observered samples (qx), e.g. {'global':{px:qx}}. 
                Defaults to {}.
        var_dict (dict, optional): 
                trainable variables in each scope, e.g. {'global':[var1, var2]}. 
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
Usage example:
```
    inference = Hierarchy_SVI(vi_types={'global':vi_type},var_dict={'global':model.parameters()},learning_rate={'global':0.001},train_size=TRAIN_SIZE)        
      
```

##### Methods

  [update](https://github.com/yc14600/hsvi/wiki/Tensorflow-HSVI-Methods/#update)

  [_build_loss_and_gradients](https://github.com/yc14600/hsvi/wiki/Tensorflow-HSVI-Methods/#_build_loss_and_gradients)

  [_build_scope_loss_and_gradients](https://github.com/yc14600/hsvi/wiki/Tensorflow-HSVI-Methods/#_build_scope_loss_and_gradients)

  [_build_reparam_ELBO_and_grads](https://github.com/yc14600/hsvi/wiki/Tensorflow-HSVI-Methods/#_build_reparam_ELBO_and_grads)

  [_build_MAP_MLE_and_grads](https://github.com/yc14600/hsvi/wiki/Tensorflow-HSVI-Methods/#_build_MAP_MLE_and_grads)

  [_config_optimizer](https://github.com/yc14600/hsvi/wiki/Tensorflow-HSVI-Methods/#_config_optimizer)

##### Attributes

Attributes are as the same as [Parameters](#Parameters).
