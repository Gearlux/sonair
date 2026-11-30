"""Flow graphs sonair ships: a classifier run on one record, ready to be written as a model package.

``timm_classifier.model.yaml`` — the picture prepared as the training example prepares it, the classifier, and its
class; beside them the entries an analysis reads (the logits, the pooled features its head reads, and the frame the
network saw the picture in). ``examples/package_timm.yaml`` writes it as a package with its stages.
"""
