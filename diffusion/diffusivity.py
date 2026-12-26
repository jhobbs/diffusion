"""How fast water spreads in paper, D_w(w), and dyes in the water: what make_stepper (solver.py) is given.

A diffusivity is any function of the water w, or of (w, c) with c the dyes' concentrations.  These are the ones with
a source: LETd and the power law for the water, pore_diffusivity for a dye, thickened for ink that slows the water."""
import torch


class Diffusivity:
    """D_w(w) in m^2/s for paper at effective saturation w.  Call it like a function: D_w(w), with w a tensor (or a
    number); it gives a tensor, on the same device.

    model "LETd":  Gerlero et al. (2022), fitted to Whatman No. 1 filter paper:
                   D_max w^L / (w^L + E (1 - w)^T),  D_max = 4.660e-4 m^2/s, L = 0.004569, E = 12930, T = 1.505
    model "power": D0 w^m  (D0 in m^2/s; m = 0 is ordinary diffusion)
    """
    MODELS = ("LETd", "power")

    def __init__(self, model="LETd", D0=2.5e-5, m=1):
        if model not in self.MODELS:                   # a typo must not silently pick a model
            raise ValueError(f'diffusivity must be "LETd" or "power", not {model!r}')
        self.model, self.D0, self.m = model, D0, m

    def __call__(self, w):
        if not torch.is_tensor(w):                     # a number
            w = torch.as_tensor(w, dtype=torch.float64)
        w = w.clamp(0.0, 1.0)                          # a rounding error outside [0, 1] must not give NaN
        if self.model == "LETd":
            D_max, L, E, T_LET = 4.660e-4, 0.004569, 12930, 1.505     # T_LET is LETd's "T", not a final time
            return D_max * w**L / (w**L + E * (1 - w)**T_LET)
        return self.D0 * w**self.m

    @property
    def label(self):
        """For printing: which model, with units."""
        return "LETd (Whatman No. 1)" if self.model == "LETd" else f"D_w = {self.D0:g} w^{self.m:g} m²/s"

    @property
    def tag(self):
        """For file names."""
        return "LETd" if self.model == "LETd" else f"power_D0{self.D0:g}_m{self.m:g}"

    def __repr__(self):
        return f"Diffusivity({self.model!r})" if self.model == "LETd" else f"Diffusivity('power', D0={self.D0:g}, m={self.m:g})"


def _viscosity(c, thicken):
    """An ink's viscosity relative to water's: 1 + thicken * (the dyes' concentrations added up)."""
    return 1 + thicken * sum(c.values())


def pore_diffusivity(D_open, porosity, thicken=0.0):
    """A dye's diffusivity D_d(w, c) in the water in paper's pores, from its diffusivity D_open in open water:
    D_open porosity^(1/3) w^(7/3)  (the Millington-Quirk tortuosity: the fuller the pores, the straighter the way),
    divided by the ink's viscosity 1 + thicken * (sum of the dyes' concentrations)  (Stokes-Einstein)."""
    def D_d(w, c):
        D = D_open * porosity**(1 / 3) * w**(7 / 3)
        return D / _viscosity(c, thicken) if thicken else D
    return D_d


class thickened:
    """The water's diffusivity D_w(w, c) when its dyes make it more viscous: D_w(w) / (1 + thicken * (sum of the
    dyes' concentrations)), since capillary flow goes as 1 / viscosity.  D_w is the paper's diffusivity for clean water."""

    def __init__(self, D_w, thicken):
        self.D_w, self.thicken = D_w, thicken

    def __call__(self, w, c):
        return self.D_w(w) / _viscosity(c, self.thicken) if self.thicken else self.D_w(w)

    @property
    def label(self):
        return f"{getattr(self.D_w, 'label', 'D_w')}, ink thickening {self.thicken:g}"

    @property
    def tag(self):
        return f"{getattr(self.D_w, 'tag', 'custom')}_thick{self.thicken:g}"
