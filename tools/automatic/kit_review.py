"""Experimental whole-kit matching on aligned split bounces."""
from . import phase_match,verification


def compare(source,base,shells,rows,labels,layers,pads=(),checks=()):
    """No changes to the accepted take. Requires all shell voices on one bus."""
    bank=phase_match.template_bank({n:list(g.values()) for n,g in layers.items()})
    protected=[(max(0,t-180),t+850) for t in pads]
    y,decisions=phase_match.refine(source,base,shells,rows,labels,bank,protected)
    report=verification.compare(source,base,y,rows,checks)
    return dict(decisions=decisions,checks=report,rejected=any(r['worse'] for r in report))
