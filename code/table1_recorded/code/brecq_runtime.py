"""Explicit BRECQ hyperparameters, retaining recovered defaults."""
CONFIG={}
def configure(values):CONFIG.clear();CONFIG.update(values)
def value(name,default):return CONFIG.get(name,default)
