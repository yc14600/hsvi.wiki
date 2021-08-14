### Bayesian Neural Network

Bayesian Neural Network (BNN) introduce Bayesian treatment to deep neural networks by imposing priors and posteriors on the network parameters. In this example, the prior and posterior of each parameter is defined as a Gaussian distribution and the parameters are assume to be independent from each other, which is the simplest form of BNN. For instance, the loss
<img src="https://render.githubusercontent.com/render/math?math=\mathcal{L} =\mathbb{E}_{q_{\theta}(\mathbf{z})}[\sum_{i=1}^N\log p(\mathbf{x}_i|\mathbf{z})] -D_{KL}(q_{\theta}(\mathbf{z})||p(\mathbf{z}))">, the log-likelihood could be the cross-entropy loss for usual classification tasks which is also the log-likelihood of a Categorical distribution. By the reparameterization trick the variational parameters <img src="https://render.githubusercontent.com/render/math?math=\{{\mu}, {\sigma}\}"> can be optimized through gradient back propagation. 

  * [Implementation with Tensorflow](https://github.com/yc14600/hsvi/blob/master/hsvi/tensorflow/examples/example_BNN.ipynb)
  * [Implementation with Pytorch](https://github.com/yc14600/hsvi/blob/master/hsvi/pytorch/examples/example_BNN.ipynb)

### Variational Auto Encoder

### Reviewer Bias IRT model