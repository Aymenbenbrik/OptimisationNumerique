# Deep Learning Optimization Notions

## 1. Exponentially Weighted Average (EWA)

Exponentially Weighted Average is a moving average where recent values have more importance than older ones. It is widely used in time series, signal processing, and machine learning optimizers.

Formula:

v_t = β v\_(t-1) + (1 - β) x_t

Where β is the decay factor (0 \< β \< 1). Higher β means longer memory.

Example:

If β = 0.9 and values are 10, 20, 30 with v0 = 0:\
v1 = 0.1 \* 10 = 1\
v2 = 0.9 \* 1 + 0.1 \* 20 = 2.9\
v3 = 0.9 \* 2.9 + 0.1 \* 30 = 5.61

## 2. Bias Correction in Exponentially Weighted Average

When EWA starts, it is biased toward zero because the moving average starts at v0 = 0. The expected value becomes: E\[v_t\] = (1 - β\^t) μ.

To correct this bias, we use:

v_hat = v_t / (1 - β\^t)

This normalization compensates for missing past history and makes the estimate unbiased.

## 3. Momentum

Momentum accelerates gradient descent by using an exponentially weighted average of past gradients.

Formulas:

v_t = β v\_(t-1) + (1 - β) g_t

θ = θ - η v_t

Momentum reduces oscillations and speeds up convergence in consistent gradient directions.

## 4. RMSProp

RMSProp adapts the learning rate for each parameter using an exponentially weighted average of squared gradients.

Formulas:

s_t = β s\_(t-1) + (1 - β) g_t\^2

θ = θ - η g_t / (sqrt(s_t) + ε)

It prevents large updates when gradients are large and increases updates when gradients are small.

## 5. Adam Optimizer

Adam combines Momentum and RMSProp by using EWA of gradients and EWA of squared gradients.

Formulas:

m_t = β1 m\_(t-1) + (1 - β1) g_t

v_t = β2 v\_(t-1) + (1 - β2) g_t\^2

m_hat = m_t / (1 - β1\^t)

v_hat = v_t / (1 - β2\^t)

θ = θ - η m_hat / (sqrt(v_hat) + ε)

Adam is widely used because it combines fast convergence and adaptive learning rates.

## 6. Learning Rate Decay

Learning rate decay reduces the learning rate during training to improve convergence stability.

Common strategies:

1\. Time-based decay: η = η0 / (1 + decay \* epoch)

2\. Step decay: Reduce η every fixed number of epochs

3\. Exponential decay: η = η0 \* exp(-k \* epoch)

Learning rate decay helps fine-tune parameters near optimal solutions.
