"""Explicit recovered defaults; scientific overrides are recorded by the entry."""
VALUES={}
def configure(values):
 allowed={'weight_lr','quantizer_steps','quantizer_lp'}
 if set(values)-allowed:raise ValueError('Undeclared QDrop runtime parameter')
 if any(not isinstance(v,(int,float)) or v<=0 for v in values.values()):raise ValueError('Invalid positive QDrop parameter')
 if 'quantizer_steps' in values and type(values['quantizer_steps']) is not int:raise ValueError('QDrop search steps must be an integer')
 VALUES.clear();VALUES.update(values)
def value(name,default):return VALUES.get(name,default)
