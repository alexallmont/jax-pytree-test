from dataclasses import dataclass
from functools import partial
import jax
import jax.numpy as jnp


@partial(jax.tree_util.register_dataclass, data_fields=[], meta_fields=["width", "depth"])
@dataclass
class TensorBasis:
    width: int
    depth: int


@partial(jax.tree_util.register_dataclass, data_fields=["data"], meta_fields=["basis"])
@dataclass
class FreeTensor:
    data: jnp.ndarray
    basis: TensorBasis


def my_ft_op(tensor: FreeTensor) -> FreeTensor:
    return FreeTensor(
        data=3.0 * tensor.data ** 2,
        basis=tensor.basis # basis is static, forwarded
    )


def run():
    basis = TensorBasis(width=4, depth=2)
    data = jnp.array([1.0, 2.0, 3.0, 4.0])
    ft = FreeTensor(data=data, basis=basis)

    # Run Pyyhon
    print("Python:", my_ft_op(ft).data)

    # Test JIT
    print("JIT:", jax.jit(my_ft_op)(ft).data)

    # Test Grad (of sum of values)
    def scalar_output(t: FreeTensor):
        return jnp.sum(my_ft_op(t).data)

    print("Grad:", jax.grad(scalar_output)(ft).data)  # should be 2 * data * 3

    # Test Vmap: batch over 3 FreeTensors
    batched = FreeTensor(
        data=jnp.stack([data, data * 2, data * 3]), # arbitrary data, shape (3, 4)
        basis=basis
    )
    print("Batched data:", batched.data)

    def batched_op(t: FreeTensor) -> FreeTensor:
        return my_ft_op(t)

    result = jax.vmap(batched_op)(batched)
    print("Vmap result shape:", result.data.shape)
    print("Vmap result:", result.data)


if __name__ == "__main__":
    run()
