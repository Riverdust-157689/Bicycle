"""Uniform real-interaction replay. Windows never cross resets or ring overwrite."""

import torch


class Replay:
    def __init__(self, capacity, worlds, state_dim, device="cpu"):
        if capacity < 2 * worlds:
            raise ValueError("Replay must hold at least two vector steps")
        self.capacity = capacity // worlds
        self.worlds, self.device = worlds, device
        shape = (self.capacity, worlds)
        self.x = torch.empty(*shape, state_dim, device=device)
        self.y = torch.empty_like(self.x)
        self.u = torch.empty(*shape, 35, device=device)
        self.tau = torch.empty(*shape, dtype=torch.long, device=device)
        self.run = torch.zeros(*shape, dtype=torch.long, device=device)
        self.episode = torch.full(shape, -1, dtype=torch.long, device=device)
        self.serial = torch.full((self.capacity,), -1, dtype=torch.long, device=device)
        self.count = 0

    @torch.no_grad()
    def add(self, x, u, y, tau, episode):
        i, prev = self.count % self.capacity, (self.count - 1) % self.capacity
        continuation = (
            (
                (self.episode[prev] == episode)
                & (self.tau[prev] + 1 == tau)
                & (self.serial[prev] == self.count - 1)
            )
            if self.count
            else torch.zeros_like(tau, dtype=torch.bool)
        )
        run = torch.where(continuation, self.run[prev] + 1, 1).clamp_max(self.capacity)
        self.x[i].copy_(x.detach())
        self.y[i].copy_(y.detach())
        self.u[i].copy_(u.detach())
        self.tau[i].copy_(tau)
        self.episode[i].copy_(episode)
        self.run[i].copy_(run)
        self.serial[i] = self.count
        self.count += 1

    def eligible(self, window):
        if window < 1 or window > self.capacity:
            raise ValueError("Invalid replay window length")
        # serial-window+1 must still be resident, even when old run lengths persist.
        valid = (
            (self.run >= window)
            & (self.serial[:, None] >= 0)
            & (self.serial[:, None] - window + 1 >= max(0, self.count - self.capacity))
        )
        return valid.nonzero()

    def ready(self, window):
        return bool(len(self.eligible(window)))

    def _sample_ends(self, batch, window, generator):
        choices = self.eligible(window)
        if not len(choices):
            raise ValueError("No complete real replay windows")
        ids = torch.randint(len(choices), (batch,), device=self.device, generator=generator)
        return choices[ids].unbind(-1)

    def windows(self, batch, window, generator=None):
        end, world = self._sample_ends(batch, window, generator)
        rows = (end[:, None] + torch.arange(1 - window, 1, device=self.device)) % self.capacity
        ids = world[:, None].expand_as(rows)
        states = torch.cat((self.x[rows[:, :1], ids[:, :1]], self.y[rows, ids]), 1)
        return states, self.u[rows, ids]

    def starts(self, batch, generator=None):
        row, world = self._sample_ends(batch, 1, generator)
        return self.x[row, world].clone(), self.tau[row, world].clone()

    def state_dict(self):
        """Only serialize resident rows; unfilled torch.empty memory is excluded."""
        size = min(self.count, self.capacity)
        return {
            "capacity": self.capacity,
            "worlds": self.worlds,
            "count": self.count,
            "buffers": {
                key: getattr(self, key)[:size].detach().cpu().clone()
                for key in ("x", "y", "u", "tau", "run", "episode", "serial")
            },
        }

    @torch.no_grad()
    def load_state_dict(self, state):
        if state["capacity"] != self.capacity or state["worlds"] != self.worlds:
            raise ValueError("Resume replay capacity or parallel world count differs")
        count = state["count"]
        if type(count) is not int or count < 0:
            raise ValueError("Invalid replay count")
        size = min(count, self.capacity)
        for key in ("x", "y", "u", "tau", "run", "episode", "serial"):
            target, value = getattr(self, key), state["buffers"][key]
            if value.shape != target[:size].shape or value.dtype != target.dtype:
                raise ValueError(f"Resume replay buffer differs: {key}")
            if key in ("x", "y", "u") and not torch.isfinite(value).all():
                raise ValueError(f"Nonfinite resume replay buffer: {key}")
        self.run.zero_()
        self.episode.fill_(-1)
        self.serial.fill_(-1)
        for key, value in state["buffers"].items():
            getattr(self, key)[:size].copy_(value)
        self.count = count
