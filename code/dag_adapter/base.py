"""Adapter interface shared by every P38 baseline.

A baseline adapter must expose:
    build(dataset, seed) -> model callable
    forward(model, batch) -> [B, 24, N, 1] in the frozen normalized target space
    capabilities -> dict recorded in BASELINE_INPUT_CAPABILITY_MATRIX.csv

The forward result is always normalized PM2.5; the trainer applies the frozen
Train-only scaler once, so all baselines share one inverse-transform path.
"""


class BaselineAdapter:
    name = "abstract"
    paper = ""
    repo = ""
    commit = ""
    uses_future_covariates = False
    uses_adjacency = False
    uses_geo = False
    uses_time_marks = False
    architecture_modified = False
    notes = ""

    def build(self, dataset, seed, device="cpu"):
        raise NotImplementedError

    def forward(self, model, batch):
        raise NotImplementedError

    def capabilities(self):
        return dict(
            model=self.name,
            future_covariates=self.uses_future_covariates,
            adjacency=self.uses_adjacency,
            geo=self.uses_geo,
            time_marks=self.uses_time_marks,
            architecture_modified=self.architecture_modified,
            paper=self.paper,
            repo=self.repo,
            commit=self.commit,
            notes=self.notes,
        )
