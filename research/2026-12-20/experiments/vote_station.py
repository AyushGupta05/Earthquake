"""P49 one-station assistant. No event, target, other station or future input."""
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from experiments.replay import DURATIONS
from experiments.station_policy import FieldRules,filename,site_name
from experiments.useful_vote import share


def fraction(file,tag,k):
    with open(file,newline="",encoding="utf-8") as f:
        settings = list(csv.DictReader(f))
    if any(row["catalogue"]!=tag for row in settings):
        raise ValueError("Wrong vote catalogue")
    rows = [row for row in settings if int(row["fold"])==k]
    if len(rows)!=len(DURATIONS) or sorted(int(r["seconds"]) for r in rows)!=list(DURATIONS):
        raise ValueError("Missing fold or repeated deadline")
    g = float(rows[0]["common"])
    for r in rows:
        measured = float(share(float(r["useful"]),float(r["length"])))
        if not 0.<=g<=1. or abs(measured-g)>1.e-12 or g!=float(r["common"]):
            raise ValueError("Inconsistent specialist fraction")
    return g


def combine(points,g):
    """The two branches already contain the P45 rounding and P36 readout."""
    a,b = points["P45_peer"],points["P36_binary_mean"]
    if not (np.shape(a)==np.shape(b) and np.isfinite([a,b]).all() and 0.<=g<=1.):
        raise ValueError("Missing paired forecasts or invalid fraction")
    return {**points,"P49":a+g*(b-a)}


class VoteStation:
    """Load a fixed policy once and retain it for repeated calls."""
    def __init__(self,folder,tag,k,accelerate=False):
        folder = Path(folder)
        file = filename(folder,tag,k)
        with open(folder/f"decisions_{tag}_manifest.csv",encoding="utf-8",newline="") as f:
            found = [r for r in csv.DictReader(f) if int(r["fold"])==k]
        if (len(found)!=1 or found[0]["file"]!=file.name or
                found[0]["sha256"]!=sha256(file.read_bytes()).hexdigest()):
            raise ValueError("Unexpected decision file digest")
        self.policy = FieldRules(file,tag,k,accelerate)
        self.g = fraction(folder/f"vote_{tag}_fits.csv",tag,k)
        self.tag,self.fold = tag,k

    def forecast(self,model,wave,factors,station,seconds,accelerometer,site=None):
        """One exact-length prefix. An absent site has a zero trained offset."""
        key = (-1,"unregistered") if site is None else site
        points = self.policy.forecast(model,wave,factors,station,seconds,accelerometer,key)
        return combine(points,self.g)

    def correct(self,masses,seconds,station,spec,motion,sites=None):
        """One or many observations at one deadline, given their model distributions."""
        keys = ([""]*len(station) if sites is None else
                [site_name(*item) if item is not None else "" for item in sites])
        return combine(self.policy.correct(masses,seconds,station,spec,motion,keys),self.g)
