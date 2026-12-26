import torch
import numpy as np

data = [[1,2], [3,4]]
x_data = torch.tensor(data)
np_array = np.array(data)
np_data = torch.from_numpy(np_array)

x_ones = torch.ones_like(x_data)  # retains the properties of x_data
print(x_ones)

x_rand = torch.rand_like(x_data, dtype = torch.float)
print(x_rand)

shape = (2,3)
x_rand = torch.rand(shape)
print(f"Random Tensor: \n {x_rand}")
print(f"Shape of tensor: {x_rand.shape} \n Datatype of tensor: {x_rand.dtype} \n Device tensor is stored on: {x_rand.device}")
#%%
# We move our tensor to the current accelerator if available
tensor = x_rand
if torch.accelerator.is_available():
    tensor = tensor.to(torch.accelerator.current_accelerator())

tensor = torch.ones(4,4)
print(f"First row: {tensor[0]}")
print(f"Last column: {tensor[:,-1]}")
tensor[:,1] = 0
print(tensor)

t1 = torch.cat([tensor, tensor, tensor], dim = 1)
print(t1, t1.shape)
#t2 = torch.cat([tensor, tensor, tensor], dim = 0)
#print(t2, t2.shape)

agg = tensor.sum()
agg_item= agg.item()
print(agg_item, type(agg_item))
#careful: you can only get item from something that only has one element
# %%

print(f"tensor \n")
tensor.add_(5)
print(tensor)

# %%
t = torch.ones(5)
print(f"t: {t}")
n = t.numpy()
print(f"n: {n}")
# %%
