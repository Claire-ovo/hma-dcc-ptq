"""PD-Quant/CL-Calib explicit parameters with recovered original defaults."""
CONFIG={}
def configure(values):CONFIG.clear();CONFIG.update(values)
def value(name,default):return CONFIG.get(name,default)
