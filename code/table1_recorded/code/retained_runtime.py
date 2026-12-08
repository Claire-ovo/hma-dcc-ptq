"""Explicit CLI values for existing PTQ parameters, with original defaults."""
CONFIG={}
def configure(values):
 CONFIG.clear();CONFIG.update(values)
def value(name,original_default):return CONFIG.get(name,original_default)
