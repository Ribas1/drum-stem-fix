"""Offline driver. Front end and kit renderer are supplied by the host."""
import json
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from .cymbal_balance import balance
from .evidence import measure
from .dynamics import match
from . import cymbal_context as context
from .cymbal_match import analyse, select
from .transcription_audit import audit, features, shortlist
from .performance import refine
from .recover_performance import read_audio
from .crash_detection import apply as detect_crashes
from .roll_recovery import recover as recover_rolls
from .tom_spill import apply as screen_toms
from . import groove


def save(path, data):
    path.write_text(json.dumps(data,default=lambda a:a.item(),allow_nan=False))


def run(source, dest, transcribe, stereo_draft, bounce, finish, *, crash_notes=(49,49),
        preserved=(), articulation_model=None, reviewed=(), cymbal_bank=None,
        source_cymbals=False, backing=None):
    """Run in a new directory. No prior song drafts or target files as inputs."""
    if source_cymbals and not cymbal_bank:
        raise ValueError('Source cymbals require a calibrated kit')
    source,dest = Path(source),Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    transcribe(source,dest/'draft')
    stereo_draft(dest)
    curves,data = measure(dest/'draft/Original-Drums.wav',dest/'draft/Preclean-Drums.wav',
                          dest/'initial.wav',dest/'initial.mid')
    save(dest/'evidence.json',data)
    rows,log = refine(curves,data)
    save(dest/'decisions.json',log)
    save(dest/'performance.json',rows)
    if not rows:
        raise ValueError('No detected performance')
    events = finish(dest,rows,curves,data)
    hits = []
    if crash_notes is not None:
        events,hits = detect_crashes(
            read_audio(dest/'draft/Original-Drums.wav'),
            read_audio(dest/'draft/Preclean-Drums.wav'),
            events,preserved,crash_notes)
        save(dest/'crash-detection.json',hits)
    original = read_audio(dest/'draft/Original-Drums.wav')
    events,rolls = recover_rolls(original,events,preserved)
    events,rolls,report = screen_toms(original,backing,events,rolls)
    save(dest/'roll-recovery.json',rolls)
    if backing is not None:
        save(dest/'tom-spill.json',report)
    save(dest/'pre-groove.json',events)
    events,edits = groove.recover(original,events,preserved)
    save(dest/'groove.json',edits)
    raw = features(original)
    clean_path = dest/'draft/Preclean-Drums.wav'
    clean = features(read_audio(clean_path)) if clean_path.exists() else raw
    save(dest/'audit.json',audit(raw,clean,events,articulation_model,preserved))
    save(dest/'listen.json',shortlist(raw,clean,hits,articulation_model,reviewed))
    save(dest/'events.json',events)
    from .roll_expression import passages
    locks = [(t-55,t+55) for t in preserved]
    save(dest/'roll-groups.json',passages(original,events,rolls,locks))
    buses = bounce(dest,events)
    if isinstance(buses,dict) and 'groove_buses' in buses:
        bed,control,trial = buses['groove_buses']
        if bed.shape!=original.shape or not np.isfinite(bed).all():
            raise ValueError('Invalid accompaniment bus')
        shells,levels = groove.render(original,control,trial,events,edits)
        save(dest/'groove-levels.json',levels)
        wavfile.write(dest/'Groove-Drums.wav',48000,(bed+shells).astype('f'))
    if isinstance(buses,dict) and 'roll_buses' in buses:
        other,isolated = buses['roll_buses']
        shaped,_ = render_rolls(dest,original,events,rolls,other,isolated,locks)
        wavfile.write(dest/'Roll-Drums.wav',48000,(other+shaped).astype('f'))
    if isinstance(buses,dict) and 'cymbal_buses' in buses:
        kit = buses['cymbal_buses']
        layers = list(kit['crashes']) if cymbal_bank else kit['crashes']
        matched,changes = balance(
            original,kit['mix'],kit['hats'],
            events,layers,preserved)
        save(dest/'cymbal-balance.json',changes)
        if 'instrument_buses' in kit:
            matched,edits = match(original,matched,events,kit['instrument_buses'],preserved)
            save(dest/'dynamics.json',edits)
        if source_cymbals:
            reference = kit.get('reference',original)
            a = context.frames(reference)
            b = context.frames(read_audio(clean_path)) if clean_path.exists() else a
            observations = context.identify(a,b,events,context.dictionary(cymbal_bank),reference)
            matched,phase = context.preserve(reference,matched,a,b,events,observations,preserved)
            save(dest/'cymbal-context.json',observations)
            np.save(dest/'cymbal-phase.npy',phase.astype('uint8'))
        elif cymbal_bank:
            ranking = analyse(original,read_audio(clean_path) if clean_path.exists() else original,
                              events,cymbal_bank,preserved)
            trims = {(c['ms'],c['note']):c['db'] for c in changes if c['voice']=='crash'}
            isolated = {(t,n):x*10**(trims.get((t,n),0)/20) for t,n,x in layers}
            isolated.update(kit.get('post_gain_layers',{}))
            reference = kit.get('reference',original)
            matched,events,decisions = select(reference,matched,events,isolated,
                                              cymbal_bank,ranking,preserved)
            save(dest/'cymbal-ranking.json',ranking)
            save(dest/'cymbal-selection.json',decisions)
            save(dest/'events.json',events)
            # The older audit groups cymbals into four broad classes.
            proxy = {'closed hat':42,'open hat':46,'partial hat':46,'ride':51,
                     'crash':49,'splash':49,'China':49}
            coarse = {n:proxy[f] for (n,_),(f,_,_) in cymbal_bank.items() if f in proxy}
            mapped = [(t,coarse.get(n,n),z) for t,n,z in events]
            save(dest/'audit.json',audit(raw,clean,mapped,articulation_model,preserved))
        # Float output leaves headroom management to the host.
        wavfile.write(dest/'Balanced-Drums.wav',48000,matched.astype('f'))
    elif source_cymbals:
        raise ValueError('Source cymbals require a baseline bus')
    return events


def full_midi(dest, source, clean, hybrid, events, observations, bank, bounce_midi,
              gain=1., protected=()):
    """M24 second pass. bounce_midi receives only MIDI rows and returns stereo."""
    from .cymbal_midi import refit,retain,compare,audit_pairs
    from .recovery import validate
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    validate(source,events)
    validate(clean,[])
    if source.shape!=clean.shape:
        raise ValueError('Unaligned source views')
    def render(rows):
        audio = bounce_midi(rows)*gain
        validate(audio,[])
        if audio.shape!=source.shape:
            raise ValueError('Unaligned bounce')
        return audio
    control = render(events)
    proposed,changes = refit(context.frames(source),context.frames(clean),
                             events,observations,bank,gain,protected)
    trial = render(proposed)
    rows,decisions = retain(source,hybrid,control,trial,events,changes)
    final = render(rows)
    scores = compare(source,dict(control=control,hybrid=hybrid,full_midi=final))
    save(dest/'pair-audit.json',audit_pairs(source,rows,observations,bank,gain))
    save(dest/'proposals.json',changes)
    save(dest/'decisions.json',decisions)
    save(dest/'events.json',rows)
    save(dest/'comparison.json',scores)
    wavfile.write(dest/'Full-MIDI.wav',48000,final.astype('f'))
    return rows


def refine_decay(dest,source,baseline,rows,bank,bounce_midi,gain=1.,protected=()):
    """M25 with a frozen M24 reference and matching MIDI-only renderer."""
    from .cymbal_decay import propose,assess,retain
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    trial,changes = propose(source,baseline,rows,bank,gain,protected)
    checks = assess(source,baseline,bounce_midi(trial)*gain,changes)
    final = retain(rows,checks)
    audio = bounce_midi(final)*gain
    review = assess(source,baseline,audio,[r for r in changes
                                          if (r['ms'],*r['new']) in final])
    save(dest/'trial.json',checks)
    save(dest/'review.json',review)
    save(dest/'events.json',final)
    wavfile.write(dest/'Full-MIDI.wav',48000,audio.astype('f'))
    return final


def source_match(dest,source,rows,bank,bounce_bus,examples=(),protected=()):
    """M26. Host renders isolated buses with fixed gain and alignment."""
    from .cymbal_transfer import identify, match as transfer
    from .recovery import validate
    validate(source,rows)
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    shell = bounce_bus([r for r in rows if r[1] in context.SHELL])
    updated,report = identify(source,shell,rows,bank,protected,examples)
    metal = bounce_bus([r for r in updated if r[1] not in context.SHELL])
    audio,params = transfer(source,shell,metal,updated,protected)
    save(dest/'events.json',updated)
    save(dest/'identification.json',report)
    np.savez_compressed(dest/'transfer.npz',**params)
    wavfile.write(dest/'Matched.wav',48000,audio.astype('f'))
    return updated


def refine_cymbals(dest,source,base,shell,rows,bank,bounce_metal,gain=1.,protected=()):
    """M27. Base and shell are frozen aligned M26 renders at listening gain."""
    from . import cymbal_audit as review
    from .cymbal_transfer import match as transfer
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    edits = review.propose(source,base,shell,rows,bank,gain,protected)
    trial_rows = review.apply(rows,edits)
    if edits:
        metal = bounce_metal([r for r in trial_rows if r[1] not in context.SHELL])
        trial,_ = transfer(source,shell,metal,trial_rows,protected)
    else:
        trial = base
    audio,final,report = review.verify(source,base,trial,rows,edits)
    save(dest/'events.json',final)
    save(dest/'audit.json',report)
    wavfile.write(dest/'Matched.wav',48000,audio.astype('f'))
    return final


def identify_cymbals(dest,source,base,shell,rows,bank,bounce_metal,protected=(),previous=None):
    """M28. Choose MIDI from normalized evidence before the production pass."""
    from . import cymbal_identity as identity
    from .cymbal_transfer import match as transfer
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    edits = identity.select(source,base,shell,rows,bank,protected)
    trial_rows = identity.apply(rows,edits)
    if edits:
        metal = bounce_metal([r for r in trial_rows if r[1] not in context.SHELL])
        trial,_ = transfer(source,shell,metal,trial_rows,protected)
    else:
        trial = base
    audio,final,report = identity.decide(source,base,shell,rows,edits,trial,bank,previous,protected)
    save(dest/'events.json',final)
    save(dest/'audit.json',report)
    wavfile.write(dest/'Matched.wav',48000,audio.astype('f'))
    return final


def sequence_cymbals(dest,source,base,shell,rows,bank,bounce_metal,protected=()):
    """M29. Compare isolated performance and production alternatives."""
    from . import cymbal_sequence as seq
    from .cymbal_transfer import match as transfer
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    edits = seq.plan(source,base,shell,rows,bank,protected)
    trial_rows = seq.apply(rows,edits)
    if any(e['old']!=e['new'] for e in edits):
        metal = bounce_metal([r for r in trial_rows if r[1] not in context.SHELL])
        trial,_ = transfer(source,shell,metal,trial_rows,protected)
    else:
        trial = base
    audio,final,report = seq.review(source,base,shell,trial,rows,edits)
    save(dest/'events.json',final)
    save(dest/'audit.json',report)
    wavfile.write(dest/'Matched.wav',48000,audio.astype('f'))
    return final


def rhythmic_cymbals(dest,source,base,shell,rows,labels,bounce_metal,protected=()):
    """M30. Retain the frozen performance unless a rendered phrase improves."""
    from . import cymbal_pulse as pulse
    from .cymbal_transfer import match as transfer
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    groups = pulse.plan(source,rows,labels,protected)
    trial_rows = pulse.update(rows,groups)
    trial = base
    if any(r['new'] for r in groups):
        metal = bounce_metal([r for r in trial_rows if r[1] not in context.SHELL])
        trial,_ = transfer(source,shell,metal,trial_rows,protected)
    audio,final,report = pulse.review(source,base,shell,trial,rows,groups)
    save(dest/'events.json',final)
    save(dest/'audit.json',report)
    wavfile.write(dest/'Matched.wav',48000,audio.astype('f'))
    return final


def continuity(dest,source,base,shell,rows,labels,bounce_metal,protected=(),cases=()):
    """M31. Build a song-local model and enforce listening regressions."""
    from . import cymbal_continuity as model
    from .cymbal_transfer import match as transfer
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    report = model.infer(source,shell,rows,labels,protected)
    trial_rows = model.revise(rows,report)
    trial = base
    if any(r['new'] for r in report):
        metal = bounce_metal([r for r in trial_rows if r[1] not in context.SHELL])
        trial,_ = transfer(source,shell,metal,trial_rows,protected)
    audio,final,log,checks = model.review(source,base,shell,trial,rows,report,cases)
    save(dest/'events.json',final)
    save(dest/'model.json',report)
    save(dest/'audit.json',log)
    save(dest/'regressions.json',checks)
    wavfile.write(dest/'Matched.wav',48000,audio.astype('f'))
    return final


def phrase_cymbals(dest,source,base,shell,rows,labels,bounce_metal,protected=(),cases=()):
    """M32. Select and verify complete phrase paths before committing edits."""
    from . import cymbal_phrase as model
    from .cymbal_transfer import match as transfer
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    groups = model.plan(source,rows,labels,protected)
    trial_rows = model.update(rows,groups)
    trial = base
    if any(r['new'] for r in groups):
        metal = bounce_metal([r for r in trial_rows if r[1] not in context.SHELL])
        trial,_ = transfer(source,shell,metal,trial_rows,protected)
    audio,final,log,checks = model.review(source,base,shell,trial,rows,groups,cases)
    save(dest/'phrases.json',groups)
    save(dest/'events.json',final)
    save(dest/'audit.json',log)
    save(dest/'regressions.json',checks)
    wavfile.write(dest/'Matched.wav',48000,audio.astype('f'))
    return final


def phrase_audio(dest,source,base,shell,rows,groups,cases=(),protected=()):
    """M33 takes all phrase observations, including unchanged M32 paths."""
    from .phrase_audio import process
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    audio,report,checks = process(source,base,shell,rows,groups,cases,protected)
    save(dest/'events.json',rows)
    save(dest/'audit.json',report)
    save(dest/'regressions.json',checks)
    wavfile.write(dest/'Matched.wav',48000,audio.astype('f'))
    return rows


def render_rolls(dest, source, events, hits, other, isolated, protected=()):
    """Finish an SD3 bounce from disjoint non-roll and roll buses.

    Partition tom rows using roll_expression.passages before rendering.
    All arrays must use the same timeline and level. The kit host owns
    the export of MIDI and the rendering of both buses.
    """
    from .roll_expression import passages, match
    groups = passages(source, events, hits, protected)
    matched, report = match(source, other, isolated, groups)
    save(Path(dest)/'roll-expression.json', report)
    return matched, report


def track_cymbals(dest,source,base,bed,rows,samples,labels,bounce,preserved=()):
    """M57 offline kit pass. bounce receives non-kick/snare MIDI rows."""
    from . import metal_track as mt
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    plans=mt.proposals(source,rows,mt.signatures(samples),labels,preserved)
    save(dest/'tracks.json',plans)
    variants={}
    if plans:
        for name in ('identified','anchor'):
            notes=[]
            choices=[]
            for h in plans:
                note=h['new'][0][1]
                if name=='anchor':
                    pool=[n for _,n,_ in h['old'] if labels.get(n)==h['voice']]
                    note=max(sorted(set(pool)),key=pool.count)
                notes.append(note)
                choices.append(dict(h,new=[[t,note,v] for t,_,v in h['new']]))
            proposed=mt.apply(rows,choices)
            mt.validate(source,proposed)
            variants[name]=(bounce([r for r in proposed if r[1] not in (36,38)]),notes)
    result,chosen,report=mt.verify(source,base,bed,variants,plans)
    final=mt.apply(rows,chosen)
    mt.validate(source,final)
    save(dest/'events.json',final)
    save(dest/'decisions.json',report)
    save(dest/'accepted.json',chosen)
    wavfile.write(dest/'Matched.wav',48000,result.astype('f'))
    return final


def match_phrase_voices(dest,source,base,shells,rows,spans,bank,labels,bounce,
                        preserved=(),*,allow_family_changes=False):
    """Match sound only. bounce renders the supplied cymbal event list."""
    from . import phrase_voice as pv
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    plans=pv.plan(source,shells,rows,spans,bank,labels,preserved)
    save(dest/'scores.json',plans)
    buses={}
    tags=['control','common','family','alternate']
    if allow_family_changes:
        tags.append('contrast')
    if plans:
        for tag in tags:
            draft=pv.assign(rows,plans,labels,[tag]*len(plans))
            buses[tag]=bounce([r for r in draft if r[1] not in pv.SHELL])
    y,final,log=pv.select(source,base,shells,rows,plans,labels,buses)
    save(dest/'decisions.json',log)
    save(dest/'events.json',final)
    wavfile.write(dest/'Matched.wav',48000,y.astype('f'))
    return final
