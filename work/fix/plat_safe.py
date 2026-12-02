"""(2026-11-23) Read the platinum-benchmark response caches (pickles) without executing anything from them: a
restricted unpickler that allows only plain containers and scalars. usage: import plat_safe; plat_safe.load(path)"""
import pickle, io, collections
SAFE = {("builtins", n) for n in ("dict", "list", "tuple", "set", "frozenset", "str", "bytes", "int", "float", "bool", "complex", "bytearray")} | {("collections", "OrderedDict"), ("collections", "defaultdict")}
class R(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in SAFE: return getattr(__import__(module), name) if module == "builtins" else getattr(collections, name)
        raise pickle.UnpicklingError(f"blocked: {module}.{name}")
def load(path):
    with open(path, "rb") as f: return R(f).load()
