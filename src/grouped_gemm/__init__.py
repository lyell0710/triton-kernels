"""Single-GPU MoE grouped GEMM kernels."""
from importlib import import_module
from pkgutil import iter_modules

__all__ = ['triton_grouped_gemm_matched', 'triton_grouped_gemm_tuned']


def __getattr__(name):
    # Keep offline workload utilities usable without GPU dependencies.
    if name in __all__:
        for info in iter_modules(__path__):
            if info.name.startswith(('test_', 'bench_', 'workload_gen')):
                continue
            module = import_module(f'.{info.name}', __name__)
            if hasattr(module, name):
                globals()[name] = getattr(module, name)
                return globals()[name]
    raise AttributeError(f'{__name__} has no export {name!r}')
