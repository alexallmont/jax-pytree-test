import jax
import jax.numpy as jnp

def my_fn(x):
    return x**3 + x**2 + 1

def run():
    # Input test values
    x = 3.0

    # Plain Python function
    print("Non-JIT:", my_fn(x))
    print("Jaxpr:")
    print(jax.make_jaxpr(my_fn)(x))

if __name__ == "__main__":
    run()
