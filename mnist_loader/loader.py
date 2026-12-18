from torchvision import datasets

train_set = datasets.MNIST(root= "data/", download=True, train=True)
test_set = datasets.MNIST(root="data/", download=True, train=False)
