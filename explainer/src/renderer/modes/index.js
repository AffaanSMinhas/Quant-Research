// modes/index.js — the registry of render modes. A scene picks one with
// render.mode (default 'series'). To add a chart, write a mode file and
// register it here; the renderer and the scenes need no other changes.

import series from './series.js';
import twoPrice from './twoPrice.js';
import pctDerive from './pctDerive.js';
import additivity from './additivity.js';
import logCount from './logCount.js';
import compound from './compound.js';
import slope from './slope.js';
import histogram from './histogram.js';
import sigmaCalc from './sigmaCalc.js';
import scatter from './scatter.js';
import heatmap from './heatmap.js';
import pcaCloud from './pcaCloud.js';
import frontier from './frontier.js';
import pcaBars from './pcaBars.js';
import linTransform from './linTransform.js';

export const MODES = {
  series, twoPrice, pctDerive, additivity, logCount, compound, slope,
  histogram, sigmaCalc, scatter, heatmap, pcaCloud, frontier, pcaBars, linTransform,
};
