"""Humanoid character system: fixed template + DNA blendshapes + expression morphs + skin textures; text/measurement -> DNA.

template.py  SDF mannequin -> mesh, skeleton, skin weights, landmarks     uvlayout.py  anatomical UV charts
dna.py       parameters, blendshape fields, proportion LBS, measurements   text.py      vocabulary, captions, rule parser
learn.py     text -> DNA model (synthetic training, evaluation)            build.py     DNA -> asset in the job store
"""
