***Part 1***

**Tasks**
- Implement a linear regression model using MSE loss
- Implement gradient descent to train the model for at least 10 epochs
- Plot the fitted line vs data points. The horizontal axis is the ground truth and the vertical axis is the predicted value
- Plot the loss for each epoch

**Imports**
- given import is sklearn.datasets make_regression, this is used to generate dummy data to work with.
- also from sklearn, train_test_split for train test split
- torch
- matplotlib.pyplot

**Methodology**
X = torch.from_numpy(X_numpy).float()
y = torch.from_numpy(y_numpy).float().reshape(-1, 1)

the above converts from numpy matrices into tensors that hold floats. additionally, we needed to reshape the y tensor to be 2 dimensional since it technically was only 1 dimensional

we define the class for linear regression, initializing with self, learning rate, and n_iters (epochs). Losses is defined as a simple array that we add a loss to for each epoch.
The fit function takes self, X, and y

n_samples, n_features = X.shape

X.shape simply is defined as the tuple containing the shape of each dimension of the tensor. We simply split this into two variables, samples and features.

self.weights = torch.zeros(n_features, 1, dtype=torch.float32)
self.bias = torch.zeros(1, dtype=torch.float32)
self.losses = []

The above is simple initialization to zero. The weights is basically defined to be 1 weight per feature (and there is only 1 feature). The bias is a single scalar value. requires_grad = True makes it so PyTorch tracks all operations on tensors to compute gradients later

for epoch in range(self.n_iters) is a simple for loop that goes on for as many iters as you defined in the instantiation of the LinearRegression object.

y_predicted = torch.matmul(X, self.weights) + self.bias

this code defines a new variable, y_predicted, as the tensor resulting from the tensor multiplication of X and self.weights, then adding the bias.

loss is simply computed by using the inbuilt torch.mean function to do the following all in one go:
square each error
sum them
divide by number of samples

this yields the mean squared error AKA the loss. We then append this loss to the list. Each epoch has its own loss

loss.backward() uses PyTorch's workhorse to compute gradients automatically.

with torch.no_grad():
    self.weights == self.lr * self.weights.grad
    self.bias -= self.lr * self.bias.grad

self.weights.grad contains the gradient computed by PyTorch loss.backward(). We subtract learning rate times gradient to move toward lower loss. torch.no_grad() tells PyTorch "dont track these operations" because this is just an update step, not part of the model's forward pass.

self.weights.grad.zero_()
self.bias.grad.zero_()

this ^ zeros out gradients for next iteration so we get a clean calculation each time


***Part 2***

**Tasks**
- Implement logistic regression using the sigmoid function
- Use binary cross entropy loss. Train using gradient descent
- Evaluate model accuracy for each epoch
- Plot the loss for each epoch

**Imports**

**Methodology**