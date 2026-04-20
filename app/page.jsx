'use client';

import React, { useState, useCallback, useRef } from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, ScatterChart, Scatter } from 'recharts';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Input } from '@/components/ui/input';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Badge } from '@/components/ui/badge';
import * as math from 'mathjs';
import { Download, Play, RotateCcw, ChevronDown } from 'lucide-react';

// ========================
// MATH ENGINE
// ========================

class MathEngine {
  evaluateExpression(expr, vars) {
    try {
      return math.evaluate(expr, vars);
    } catch (e) {
      throw new Error(`Expression error: ${e.message}`);
    }
  }

  evaluateFunctions(functionExprs, x, variableNames) {
    const varDict = {};
    variableNames.forEach((name, i) => {
      varDict[name] = x[i];
    });

    return functionExprs.map(expr => {
      try {
        const result = math.evaluate(expr, varDict);
        return typeof result === 'number' ? result : parseFloat(result);
      } catch (e) {
        throw new Error(`Function eval error in "${expr}": ${e.message}`);
      }
    });
  }

  computeJacobian(functionExprs, x, variableNames, epsilon = 1e-7) {
    const m = functionExprs.length;
    const n = x.length;
    const J = Array(m).fill(0).map(() => Array(n).fill(0));

    const fx = this.evaluateFunctions(functionExprs, x, variableNames);

    for (let j = 0; j < n; j++) {
      const xh = [...x];
      xh[j] += epsilon;
      const fxh = this.evaluateFunctions(functionExprs, xh, variableNames);

      for (let i = 0; i < m; i++) {
        J[i][j] = (fxh[i] - fx[i]) / epsilon;
      }
    }

    return J;
  }

  norm(v) {
    return Math.sqrt(v.reduce((sum, val) => sum + val * val, 0));
  }

  matrixVectorMultiply(A, v) {
    return A.map(row => row.reduce((sum, val, i) => sum + val * v[i], 0));
  }

  solveLinearSystem(A, b) {
    const n = A.length;
    if (n !== b.length) throw new Error('Dimension mismatch');
    if (A[0].length !== n) throw new Error('Matrix must be square');

    const AA = A.map(row => [...row]);
    const bb = [...b];

    // Gaussian elimination with partial pivoting
    for (let i = 0; i < n; i++) {
      let maxIdx = i;
      let maxVal = Math.abs(AA[i][i]);

      for (let k = i + 1; k < n; k++) {
        if (Math.abs(AA[k][i]) > maxVal) {
          maxVal = Math.abs(AA[k][i]);
          maxIdx = k;
        }
      }

      if (Math.abs(AA[maxIdx][i]) < 1e-14) {
        throw new Error('Singular matrix');
      }

      [AA[i], AA[maxIdx]] = [AA[maxIdx], AA[i]];
      [bb[i], bb[maxIdx]] = [bb[maxIdx], bb[i]];

      for (let k = i + 1; k < n; k++) {
        const factor = AA[k][i] / AA[i][i];
        for (let j = i; j < n; j++) {
          AA[k][j] -= factor * AA[i][j];
        }
        bb[k] -= factor * bb[i];
      }
    }

    // Back substitution
    const x = Array(n).fill(0);
    for (let i = n - 1; i >= 0; i--) {
      x[i] = bb[i];
      for (let j = i + 1; j < n; j++) {
        x[i] -= AA[i][j] * x[j];
      }
      x[i] /= AA[i][i];
    }

    return x;
  }

  armijoLineSearch(x, dx, objectives, variableNames, alpha0 = 1, c = 1e-4, rho = 0.5) {
    const f0 = this.evaluateFunctions(objectives, x, variableNames);
    const f0Norm = this.norm(f0);

    let alpha = alpha0;
    for (let iter = 0; iter < 50; iter++) {
      const xNew = x.map((xi, i) => xi + alpha * dx[i]);
      const fNew = this.evaluateFunctions(objectives, xNew, variableNames);
      const fNewNorm = this.norm(fNew);

      if (fNewNorm <= f0Norm) {
        return alpha;
      }

      alpha *= rho;
    }

    return alpha;
  }

  estimateConditionNumber(J) {
    try {
      if (J.length !== J[0].length) return 1e8;
      let maxVal = 0;
      J.forEach(row => {
        row.forEach(val => {
          if (Math.abs(val) > maxVal) maxVal = Math.abs(val);
        });
      });
      return maxVal > 1e-10 ? Math.min(maxVal * maxVal, 1e15) : 1e15;
    } catch {
      return 1e8;
    }
  }
}

// ========================
// NEWTON OPTIMIZER
// ========================

class NewtonOptimizer {
  constructor(mathEngine) {
    this.mathEngine = mathEngine;
  }

  singleObjective(variables, objectives, params = {}) {
    const { maxIter = 100, tol = 1e-6, regularization = 0 } = params;

    const variableNames = variables.map(v => v.name);
    let x = variables.map(v => parseFloat(v.value));
    const history = [];

    for (let k = 0; k < maxIter; k++) {
      let f;
      try {
        f = this.mathEngine.evaluateFunctions(objectives, x, variableNames);
      } catch (e) {
        return {
          converged: false,
          x,
          history,
          error: `Function evaluation failed: ${e.message}`,
          iterations: k
        };
      }

      const fNorm = this.mathEngine.norm(f);

      if (fNorm < tol) {
        return {
          converged: true,
          x,
          history,
          iterations: k,
          finalError: fNorm
        };
      }

      let J;
      try {
        J = this.mathEngine.computeJacobian(objectives, x, variableNames);
      } catch (e) {
        return {
          converged: false,
          x,
          history,
          error: `Jacobian computation failed: ${e.message}`,
          iterations: k
        };
      }

      // Apply regularization for ill-conditioned systems
      if (regularization > 0) {
        const n = Math.min(J.length, J[0].length);
        for (let i = 0; i < n; i++) {
          J[i][i] += regularization;
        }
      }

      let dx;
      try {
        dx = this.mathEngine.solveLinearSystem(J, f.map(fi => -fi));
      } catch (e) {
        return {
          converged: false,
          x,
          history,
          error: `Singular Jacobian. Try enabling Tikhonov regularization.`,
          iterations: k
        };
      }

      const alpha = this.mathEngine.armijoLineSearch(x, dx, objectives, variableNames);

      if (alpha < 1e-8) {
        return {
          converged: false,
          x,
          history,
          error: 'Line search failed',
          iterations: k
        };
      }

      x = x.map((xi, i) => xi + alpha * dx[i]);

      const dxNorm = this.mathEngine.norm(dx.map(dxi => dxi * alpha));

      history.push({
        k,
        x: [...x],
        f: [...f],
        fNorm,
        dxNorm,
        alpha
      });

      if (dxNorm < tol) {
        return {
          converged: true,
          x,
          history,
          iterations: k + 1,
          finalError: fNorm
        };
      }
    }

    return {
      converged: false,
      x,
      history,
      error: `Max iterations (${maxIter}) reached`,
      iterations: maxIter
    };
  }

  multiobjective(variables, objectives, method = 'weighted_sum', params = {}) {
    const { maxIter = 100, tol = 1e-6, regularization = 0, nPoints = 50 } = params;

    const paretoFront = [];

    if (method === 'weighted_sum') {
      for (let i = 0; i < nPoints; i++) {
        const w = i / Math.max(1, nPoints - 1);
        const scalarObjective = `(${w}) * (${objectives[0]}) + (${1 - w}) * (${objectives[1]})`;

        const result = this.singleObjective(variables, [scalarObjective], { maxIter, tol, regularization });

        if (result.converged || result.x) {
          const variableNames = variables.map(v => v.name);
          try {
            const fVals = this.mathEngine.evaluateFunctions(objectives, result.x, variableNames);
            paretoFront.push({
              f1: fVals[0],
              f2: fVals[1],
              x: result.x.slice(),
              converged: result.converged
            });
          } catch (e) {
            // Skip this point
          }
        }
      }
    }

    const nonDominated = this.filterDominated(paretoFront);

    return {
      paretoFront: nonDominated,
      solutions: paretoFront,
      nSolutions: nonDominated.length,
      history: []
    };
  }

  filterDominated(solutions) {
    return solutions.filter((s1, i) => {
      return !solutions.some((s2, j) => {
        if (i === j) return false;
        return s2.f1 <= s1.f1 && s2.f2 <= s1.f2 && (s2.f1 < s1.f1 || s2.f2 < s1.f2);
      });
    });
  }
}

// ========================
// PRESETS
// ========================

const PRESETS = {
  system_2x2: {
    name: '2×2 Linear System',
    variables: [
      { name: 'x', value: 1.0, min: -10, max: 10 },
      { name: 'y', value: 1.0, min: -10, max: 10 }
    ],
    objectives: ['x + 2*y - 3', '2*x - y + 1'],
    description: 'Solve: x + 2y = 3, 2x - y = -1'
  },
  schaffer: {
    name: 'Schaffer Function',
    variables: [
      { name: 'x', value: 0.0, min: -5, max: 5 },
      { name: 'y', value: 0.0, min: -5, max: 5 }
    ],
    objectives: ['x^2', '(x-2)^2 + y^2'],
    description: 'Multiobjective: minimize x² and (x-2)² + y²'
  },
  kursawe: {
    name: 'Kursawe Function',
    variables: [
      { name: 'x1', value: 0.0, min: -5, max: 5 },
      { name: 'x2', value: 0.0, min: -5, max: 5 }
    ],
    objectives: [
      '-10*exp(-0.2*sqrt(x1^2 + x2^2))',
      'abs(x1)^0.8 + 5*sin(x1^3)'
    ],
    description: 'Kursawe multiobjective problem'
  }
};

// ========================
// UI COMPONENTS
// ========================

function SimpleSelect({ value, onChange, options, label }) {
  const [isOpen, setIsOpen] = useState(false);

  return (
    <div className="space-y-2">
      {label && <label className="text-sm font-medium">{label}</label>}
      <div className="relative">
        <button
          onClick={() => setIsOpen(!isOpen)}
          className="w-full px-3 py-2 border border-border rounded-md bg-background text-foreground text-sm flex items-center justify-between hover:bg-accent"
        >
          <span>{options.find(o => o.value === value)?.label || 'Select...'}</span>
          <ChevronDown className="h-4 w-4" />
        </button>
        {isOpen && (
          <div className="absolute top-full left-0 right-0 mt-1 border border-border rounded-md bg-card shadow-lg z-50">
            {options.map(opt => (
              <button
                key={opt.value}
                onClick={() => {
                  onChange(opt.value);
                  setIsOpen(false);
                }}
                disabled={opt.disabled}
                className={`w-full text-left px-3 py-2 text-sm hover:bg-accent ${
                  opt.disabled ? 'opacity-50 cursor-not-allowed' : ''
                } ${
                  value === opt.value ? 'bg-accent font-medium' : ''
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

function ConvergencePlot({ history }) {
  if (!history || history.length === 0) {
    return (
      <div className="flex items-center justify-center h-64 text-muted-foreground">
        Run optimization to view convergence
      </div>
    );
  }

  const chartData = history.map((h, i) => ({
    k: h.k,
    fNorm: h.fNorm,
    dxNorm: h.dxNorm
  }));

  return (
    <ResponsiveContainer width="100%" height={300}>
      <LineChart data={chartData}>
        <CartesianGrid strokeDasharray="3 3" stroke="#333" />
        <XAxis dataKey="k" stroke="#666" />
        <YAxis scale="log" stroke="#666" />
        <Tooltip contentStyle={{ backgroundColor: '#1a1a1a', border: '1px solid #444' }} />
        <Legend />
        <Line type="monotone" dataKey="fNorm" stroke="#ef4444" dot={false} name="||F(x)||" />
        <Line type="monotone" dataKey="dxNorm" stroke="#3b82f6" dot={false} name="||dx||" />
      </LineChart>
    </ResponsiveContainer>
  );
}

function ParetoPlot({ paretoFront }) {
  if (!paretoFront || paretoFront.length === 0) {
    return (
      <div className="flex items-center justify-center h-64 text-muted-foreground">
        Run multiobjective optimization to view Pareto front
      </div>
    );
  }

  const chartData = paretoFront.map(p => ({
    f1: p.f1,
    f2: p.f2
  }));

  return (
    <ResponsiveContainer width="100%" height={300}>
      <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#333" />
        <XAxis dataKey="f1" stroke="#666" />
        <YAxis dataKey="f2" stroke="#666" />
        <Tooltip contentStyle={{ backgroundColor: '#1a1a1a', border: '1px solid #444' }} />
        <Scatter data={chartData} fill="#8b5cf6" name="Pareto Front" />
      </ScatterChart>
    </ResponsiveContainer>
  );
}

function IterationsTable({ history, variables }) {
  if (!history || history.length === 0) {
    return <div className="text-center text-muted-foreground py-8">No iterations yet</div>;
  }

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-xs">
        <thead className="border-b border-border">
          <tr>
            <th className="px-2 py-1 text-left text-muted-foreground">k</th>
            {variables.map((v, i) => (
              <th key={i} className="px-2 py-1 text-left text-muted-foreground">
                {v.name}
              </th>
            ))}
            <th className="px-2 py-1 text-left text-muted-foreground">||F||</th>
          </tr>
        </thead>
        <tbody>
          {history.map((row, i) => (
            <tr key={i} className="border-b border-border">
              <td className="px-2 py-1">{row.k}</td>
              {row.x.map((val, j) => (
                <td key={j} className="px-2 py-1 font-mono">{val.toFixed(4)}</td>
              ))}
              <td className="px-2 py-1 font-mono">{row.fNorm.toFixed(2e-3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// ========================
// MAIN APP
// ========================

export default function NewtonApp() {
  const [preset, setPreset] = useState('system_2x2');
  const [variables, setVariables] = useState([...PRESETS.system_2x2.variables]);
  const [objectives, setObjectives] = useState([...PRESETS.system_2x2.objectives]);
  const [method, setMethod] = useState('single');
  const [scalarizationMethod, setScalarizationMethod] = useState('weighted_sum');
  const [maxIter, setMaxIter] = useState(100);
  const [tolerance, setTolerance] = useState(1e-6);
  const [regularization, setRegularization] = useState(0);
  const [result, setResult] = useState(null);
  const [isOptimizing, setIsOptimizing] = useState(false);
  const [activeTab, setActiveTab] = useState('convergence');

  const mathEngine = useRef(new MathEngine()).current;
  const optimizer = useRef(new NewtonOptimizer(mathEngine)).current;

  const handlePresetChange = (key) => {
    console.log('[v0] Changing preset to:', key);
    const p = PRESETS[key];
    setPreset(key);
    setVariables([...p.variables]);
    setObjectives([...p.objectives]);
    setResult(null);
  };

  const handleOptimize = async () => {
    console.log('[v0] Optimizing...');
    setIsOptimizing(true);

    try {
      await new Promise(resolve => setTimeout(resolve, 10));

      console.log('[v0] Variables:', variables);
      console.log('[v0] Objectives:', objectives);
      console.log('[v0] Method:', method);

      let res;
      if (method === 'single' || objectives.length === 1) {
        console.log('[v0] Running single-objective');
        res = optimizer.singleObjective(variables, objectives, {
          maxIter,
          tol: tolerance,
          regularization
        });
      } else {
        console.log('[v0] Running multiobjective');
        res = optimizer.multiobjective(variables, objectives, scalarizationMethod, {
          maxIter,
          tol: tolerance,
          regularization,
          nPoints: 50
        });
      }

      console.log('[v0] Result:', res);
      setResult(res);
    } catch (e) {
      console.error('[v0] Error:', e);
      setResult({ error: e.message });
    }

    setIsOptimizing(false);
  };

  const handleExport = () => {
    if (!result || !result.x) return;

    const data = {
      variables: variables.map(v => ({ name: v.name, value: v.value })),
      objectives,
      method,
      result
    };

    const json = JSON.stringify(data, null, 2);
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `newton-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="min-h-screen bg-background text-foreground p-4">
      <div className="flex flex-col lg:flex-row gap-6 max-w-7xl mx-auto">
        {/* Sidebar */}
        <div className="w-full lg:w-80 flex-shrink-0">
          <Card className="border-border bg-card sticky top-4">
            <CardHeader>
              <CardTitle>Configuration</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              {/* Preset */}
              <SimpleSelect
                label="Preset Problem"
                value={preset}
                onChange={handlePresetChange}
                options={Object.entries(PRESETS).map(([k, p]) => ({ value: k, label: p.name }))}
              />
              {PRESETS[preset] && (
                <p className="text-xs text-muted-foreground">{PRESETS[preset].description}</p>
              )}

              {/* Variables */}
              <div className="space-y-2 border-t pt-4">
                <label className="text-sm font-medium">Variables</label>
                {variables.map((v, i) => (
                  <div key={i} className="space-y-1 text-xs">
                    <div className="flex gap-2">
                      <Input
                        value={v.name}
                        onChange={e => {
                          const nv = [...variables];
                          nv[i].name = e.target.value;
                          setVariables(nv);
                        }}
                        placeholder="Name"
                        className="h-8"
                      />
                      <Input
                        type="number"
                        value={v.value}
                        onChange={e => {
                          const nv = [...variables];
                          nv[i].value = parseFloat(e.target.value);
                          setVariables(nv);
                        }}
                        placeholder="Value"
                        className="h-8"
                      />
                    </div>
                  </div>
                ))}
              </div>

              {/* Objectives */}
              <div className="space-y-2 border-t pt-4">
                <label className="text-sm font-medium">Objectives</label>
                {objectives.map((obj, i) => (
                  <Input
                    key={i}
                    value={obj}
                    onChange={e => {
                      const no = [...objectives];
                      no[i] = e.target.value;
                      setObjectives(no);
                    }}
                    placeholder={`f${i + 1}`}
                    className="text-xs h-8"
                  />
                ))}
              </div>

              {/* Method */}
              <div className="border-t pt-4 space-y-2">
                <SimpleSelect
                  label="Method"
                  value={method}
                  onChange={setMethod}
                  options={[
                    { value: 'single', label: 'Single-Objective' },
                    { value: 'multi', label: 'Multiobjective', disabled: objectives.length < 2 }
                  ]}
                />
              </div>

              {/* Parameters */}
              <div className="border-t pt-4 space-y-2">
                <div>
                  <label className="text-sm font-medium">Iterations: {maxIter}</label>
                  <input
                    type="range"
                    min="10"
                    max="500"
                    value={maxIter}
                    onChange={e => setMaxIter(parseInt(e.target.value))}
                    className="w-full"
                  />
                </div>
                <div>
                  <label className="text-sm font-medium">Tolerance: {tolerance.toExponential(0)}</label>
                  <input
                    type="range"
                    min="-10"
                    max="-3"
                    step="1"
                    value={Math.log10(tolerance)}
                    onChange={e => setTolerance(10 ** parseInt(e.target.value))}
                    className="w-full"
                  />
                </div>
              </div>

              {/* Buttons */}
              <div className="flex gap-2 pt-4 border-t">
                <Button onClick={handleOptimize} disabled={isOptimizing} className="flex-1">
                  <Play className="h-4 w-4 mr-2" />
                  {isOptimizing ? 'Running...' : 'Optimize'}
                </Button>
                <Button variant="outline" size="sm" onClick={() => setResult(null)}>
                  <RotateCcw className="h-4 w-4" />
                </Button>
                {result?.x && (
                  <Button variant="outline" size="sm" onClick={handleExport}>
                    <Download className="h-4 w-4" />
                  </Button>
                )}
              </div>

              {/* Status */}
              {result && (
                <Card className="border-border bg-accent/10 mt-4">
                  <CardContent className="pt-3">
                    <div className="space-y-1 text-xs">
                      {result.converged ? (
                        <>
                          <Badge className="bg-green-600">Converged</Badge>
                          <p>{result.iterations} iterations</p>
                          <p>Error: {result.finalError?.toExponential(2)}</p>
                          {result.x && (
                            <div className="mt-2 space-y-1">
                              {result.x.map((val, i) => (
                                <p key={i} className="font-mono">
                                  {variables[i]?.name} = {val.toFixed(6)}
                                </p>
                              ))}
                            </div>
                          )}
                        </>
                      ) : result.error ? (
                        <>
                          <Badge variant="destructive">Error</Badge>
                          <p className="text-muted-foreground text-xs">{result.error}</p>
                        </>
                      ) : (
                        <>
                          <Badge>Computing...</Badge>
                          <p>{result.iterations} iterations</p>
                        </>
                      )}
                    </div>
                  </CardContent>
                </Card>
              )}
            </CardContent>
          </Card>
        </div>

        {/* Main */}
        <div className="flex-1">
          <Card className="border-border bg-card">
            <CardHeader>
              <CardTitle>Analysis</CardTitle>
            </CardHeader>
            <CardContent>
              <Tabs value={activeTab} onValueChange={setActiveTab}>
                <TabsList className="grid w-full grid-cols-3">
                  <TabsTrigger value="convergence">Convergence</TabsTrigger>
                  <TabsTrigger value="pareto" disabled={method !== 'multi'}>
                    Pareto
                  </TabsTrigger>
                  <TabsTrigger value="iterations">Iterations</TabsTrigger>
                </TabsList>

                <TabsContent value="convergence">
                  <ConvergencePlot history={result?.history || []} />
                </TabsContent>

                <TabsContent value="pareto">
                  <ParetoPlot paretoFront={result?.paretoFront || []} />
                </TabsContent>

                <TabsContent value="iterations">
                  <IterationsTable history={result?.history || []} variables={variables} />
                </TabsContent>
              </Tabs>
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}
