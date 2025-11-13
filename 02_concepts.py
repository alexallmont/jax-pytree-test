# https://docs.jax.dev/en/latest/key-concepts.html

import jax
import jax.numpy as jnp

SHOW_JAXPR = True

def my_fn(x):
    return x**3 + x**2 + 1

def print_with_jaxpr(title, fn, val):
    print(f"{title}:", fn(val))
    if SHOW_JAXPR:
        print("Jaxpr:")
        print(jax.make_jaxpr(fn)(val))
        print("--------")

def run():
    # Input test values
    x = 3.0
    xs = jnp.array([1., 2., 3.])

    # Plain Python function
    print_with_jaxpr("Non-JIT", my_fn, x)

    # Compiled, traced function
    my_fn_jit = jax.jit(my_fn)
    print_with_jaxpr("JIT", my_fn_jit, x)

    # (Surprised to see that JITs can be nested)
    my_fn_jit_jit = jax.jit(my_fn_jit)
    print_with_jaxpr("JIT JIT", my_fn_jit_jit, x)

    # Computes derivative of f
    my_fn_grad = jax.grad(my_fn)
    print_with_jaxpr("Grad", my_fn_grad, x)

    # Computes derivative using JIT
    my_fn_grad_jit = jax.jit(my_fn_grad)
    print_with_jaxpr("Grad JIT", my_fn_grad_jit, x)

    # Applies f to each element in arr without Python loop
    my_fn_vmap = jax.vmap(my_fn)
    print_with_jaxpr("Vmap", my_fn_vmap, xs)

    # Vmap but with JIT
    my_fn_vmap_jit = jax.vmap(my_fn)
    print_with_jaxpr("Vmap JIT", my_fn_vmap_jit, xs)

if __name__ == "__main__":
    run()
