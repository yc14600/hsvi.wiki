
# User Guide of HSVI

## [Background](https://github.com/yc14600/hsvi/wiki/Background)
Introduces the technique background of HSVI, including brief introduction of Variational Inference (VI), Stochastic Variational Inference (SVI), and Hierarchical Stochastic Variational Inference (HSVI).

## [API](https://github.com/yc14600/hsvi/wiki/API)


In general, HSVI constructs objectives of all scopes automatically. Users need to specify which scope that latent variables and observations  belong to. HSVI also supports applying different optimizers for different scopes, hence, optimizers are configured for each scope as well. 

This package includes implementations on both tensorflow (1.15) and pytorch (1.9). The main difference is that the tensorflow version requires static graph and the pytorch version requires dynamic graph. This difference mainly lies in the definition of the model and some examples for it can be found in [Examples](https://github.com/yc14600/hsvi/wiki/Examples).

Following is the API introduction for both versions: 


#### [Tensorflow](https://github.com/yc14600/hsvi/wiki/Tensorflow-HSVI)



#### [Pytorch](https://github.com/yc14600/hsvi/wiki/Pytorch-HSVI)

## [Examples](https://github.com/yc14600/hsvi/wiki/Examples)

To demonstrate how to apply HSVI to different models, here are several examples in both Tensorflow and Pytorch:  

#### [BNN](https://github.com/yc14600/hsvi/wiki/Examples/#Bayesian-Neural-Network) 

#### [VAE](https://github.com/yc14600/hsvi/wiki/Examples/#Variational-Auto-Encoder)

#### [Reviewer Bias IRT model](https://github.com/yc14600/hsvi/wiki/Examples/#Reviewer-Bias-IRT-model)
