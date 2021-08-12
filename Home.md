# User Guide of HSVI

## Background

In probabilistic models, the posterior of a random variable <img src="https://render.githubusercontent.com/render/math?math=\mathbf{z}"> can be expressed through the Bayesian rule:

<img src="https://render.githubusercontent.com/render/math?math=p(\mathbf{z}|\mathbf{x}) =  \frac{p(\mathbf{x}|\mathbf{z})p(\mathbf{z})}{p(\mathbf{x})}">

Probabilistic models construct a model through a set of latent random variables. These variables represent different underlying factors that we want to understand. The objective of such models is often to infer the posterior of latent variable <img src="https://render.githubusercontent.com/render/math?math=\mathbf{z}"> given observations <img src="https://render.githubusercontent.com/render/math?math=\mathbf{x}">. **Variational Inference (VI)** is a family of methods for approximating such posteriors, which has been well studied and widely applied in practice.

### VI & SVI

The basic idea of VI is to define an approximation <img src="https://render.githubusercontent.com/render/math?math=q(\mathbf{z})"> of the true posterior <img src="https://render.githubusercontent.com/render/math?math=p(\mathbf{z}|\mathbf{x})"> and minimize the KL-divergence between them. Minimizing the KL-divergence in VI is commonly transformed to maximizing the ELBO to avoid the intractable computation of the marginal probability <img src="https://render.githubusercontent.com/render/math?math=\log p(\mathbf{x})">: 
 
<img src="https://render.githubusercontent.com/render/math?math={D}_{KL}(q(\mathbf{z})||p(\mathbf{z}|\mathbf{x}))=\mathbb{E}_{q}[\log q(\mathbf{z})]-\mathbb{E}_q[\log p(\mathbf{x,z})] %2B \log p(\mathbf{x}) \ge 0">
<img src="https://render.githubusercontent.com/render/math?math=\rightarrow \log p(\mathbf{x}) \ge \mathbb{E}_q[\log p(\mathbf{x,z})]-\mathbb{E}_{q}[\log q(\mathbf{z})] = \mathcal{L}_{\rm{ELBO}}">
 
The variational posterior <img src="https://render.githubusercontent.com/render/math?math=q(\mathbf{z})"> is usually defined in a tractable form and parameterized by certain parameters, denoted as <img src="https://render.githubusercontent.com/render/math?math=q_{\theta}(\mathbf{z})">. <img src="https://render.githubusercontent.com/render/math?math=\theta"> is also called the variational parameter and represents the (set of) parameter(s) that we want to optimize. Moreover, the joint distribution <img src="https://render.githubusercontent.com/render/math?math=p(\mathbf{x,z})"> can be obtained by <img src="https://render.githubusercontent.com/render/math?math=p(\mathbf{x,z}) = p(\mathbf{x}|\mathbf{z})p(\mathbf{z})">, where <img src="https://render.githubusercontent.com/render/math?math=p(\mathbf{z})"> is the prior of <img src="https://render.githubusercontent.com/render/math?math=\mathbf{z}">.

**Stochastic VI (SVI)** uses gradient descent to update parameters iteratively and obtain a solution that approximately satisfies <img src="https://render.githubusercontent.com/render/math?math=\nabla_{\theta} \mathcal{L}_{\rm{ELBO}} \approx 0">. To directly compute the gradient of <img src="https://render.githubusercontent.com/render/math?math=\theta"> for the first term <img src="https://render.githubusercontent.com/render/math?math=\mathbb{E}_{q}[\log p(\mathbf{x},\mathbf{z})]"> of <img src="https://render.githubusercontent.com/render/math?math=\mathcal{L}_{\rm{ELBO}}">, <img src="https://render.githubusercontent.com/render/math?math=\mathbf{z}"> needs to be expressed as a deterministic and differentiable function of <img src="https://render.githubusercontent.com/render/math?math=\theta">.  Kingma et al. 2013 introduced **reparameterization trick** to achieve this goal. It uses a differentiable transformation <img src="https://render.githubusercontent.com/render/math?math=g(\epsilon, \theta)"> with an auxiliary noise variable <img src="https://render.githubusercontent.com/render/math?math=\epsilon"> to transform <img src="https://render.githubusercontent.com/render/math?math=\mathbf{z}">:
<img src="https://render.githubusercontent.com/render/math?math=\mathbf{z} = g(\epsilon, \theta) \ \ \text{where} \ \ \epsilon \sim p(\epsilon)">.
For example, if we define <img src="https://render.githubusercontent.com/render/math?math=q_{\theta}(\mathbf{z}) = \mathcal{N}(\mu, \sigma^2)">, where <img src="https://render.githubusercontent.com/render/math?math=\theta = \{\mu, \sigma\}">, we can transform <img src="https://render.githubusercontent.com/render/math?math=\mathbf{z}"> as <img src="https://render.githubusercontent.com/render/math?math=\mathbf{z} = \mu %2B \epsilon\sigma">, <img src="https://render.githubusercontent.com/render/math?math=\epsilon \sim \mathcal{N}(0,1)">.

In tensorflow, we can use the attribute *reparameterization_type* to check if the reparameterization trick is supported for a specific  distribution.
```
reparameterization_type: Describes how samples from the distribution are reparameterized.
Currently this is one of the static instances tfd.FULLY_REPARAMETERIZED or tfd.NOT_REPARAMETERIZED. 
```

In pytorch, to use the reparameterization trick for generating samples is by the *rsample()* method of a specific distribution.

### HSVI

Hierarchical probabilistic models can be cast in a form involving local and global latent variables, in which each local variable is defined for each observation whereas global variables are shared across observations. Local variable may depend on one or more global variables to reflect the structural relation between the latent variables. Such models are especially powerful when the underlying data structure is hierarchical.

## API


## Examples
