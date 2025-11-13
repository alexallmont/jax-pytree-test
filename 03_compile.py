import jax

def my_fn(x):
    return x**3 + x**2 + 1

def run():
    my_fn_jit = jax.jit(my_fn)
    compiled = my_fn_jit.lower(3.0).compile()
    print("Compiled executable:", compiled.as_text())

if __name__ == "__main__":
    run()
