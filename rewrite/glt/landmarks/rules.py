"""Compile two numerical JAX function bodies with a fixed training-only interface."""
import ast
import textwrap

import jax
import jax.numpy as jnp

REFERENCE = {
    'hypothesis': 'Canonical replay with original-goal supervision and random exploration.',
    'replay': 'return goal',
    'loss': 'return mean((q - target)**2) + mean((speaker - outcome)**2) + 0.1 * signaling + sum(active * (0.1 * semantic + 0.1 * spatial)) / maximum(sum(active), 1.0)',
}
INPUTS = {
    'replay': 'goal original achieved reached relabeled message time progress uniform visits distance modes',
    'loss': 'q target reward actions action goal original message active semantic spatial speaker outcome signaling progress all_q all_target all_reward modes distance velocity logits offsets',
}
OPS = {name: getattr(jnp, name) for name in (
    'abs argmax argmin clip exp log log1p max mean min maximum minimum sqrt square sum where '
    'tanh sign stack concatenate take_along_axis std arange zeros_like ones_like'
).split()}
OPS.update(softmax=jax.nn.softmax, log_softmax=jax.nn.log_softmax, stop=jax.lax.stop_gradient)
ALLOWED = (ast.Module, ast.Assign, ast.Return, ast.Name, ast.Load, ast.Store, ast.Constant,
           ast.BinOp, ast.UnaryOp, ast.Compare, ast.Call, ast.keyword, ast.Subscript,
           ast.Slice, ast.Tuple, ast.List, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow,
           ast.Mod, ast.BitAnd, ast.BitOr, ast.USub, ast.Invert, ast.Eq, ast.NotEq,
           ast.Lt, ast.LtE, ast.Gt, ast.GtE)

def compile_rule(name, body):
    tree = ast.parse(body)
    if len(list(ast.walk(tree))) > 1200 or not isinstance(tree.body[-1], ast.Return):
        raise ValueError('Use simple assignments followed by one return.')
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED):
            raise ValueError(f'Unsupported syntax: {type(node).__name__}')
        if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name) or node.func.id not in OPS):
            raise ValueError('Use only the listed math functions.')
        if isinstance(node, ast.Assign) and any(not isinstance(t, ast.Name) for t in node.targets):
            raise ValueError('Assign only to local variable names.')
        if isinstance(node, ast.Constant) and node.value is not None and type(node.value) not in (int,float,bool):
            raise ValueError('Only numeric constants and None are allowed.')
    namespace = {'__builtins__': {}, **OPS}
    source = f"def {name}({', '.join(INPUTS[name].split())}):\n" + textwrap.indent(body, '    ')
    exec(compile(source, '<training-rule>', 'exec'), namespace)
    return namespace[name]
