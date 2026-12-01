function compare_row_vs_type_compact_abs()
% =========================================================================
% 传统方法 vs 类型聚合：只输出三项对比
%   1. 规模对比
%   2. 求解时间对比
%   3. 求解目标对比
%
% 传统方法考虑两种：1. 求解器对称性检测关闭，2.求解器对称性检测打开
%
% 边界条件参数：修改 M、N、K_types
% =========================================================================

% clc; close all; rng(42);

%% ===== 改变这里，得到相应结果 =====
M = 10;
N = 40;
K_types = 500;


%% ===== 固定参数 =====
G0 = 1000;
mip_gap = 1e-6;
time_limit = 300;

J = M*N;

%% ===== 数据 =====
G = generate_data_with_K_types(M, N, G0, K_types);
R_bar = mean(G);

[typeValues, typeCounts, typeOfItem] = exact_types(G);
K = numel(typeValues);

%% ===== 求解 =====
[FA_milp1, tA1, infoA1] = solve_row_agg_abs1(M, N, J, G, R_bar, time_limit, mip_gap);
[FA_milp2, tA2, infoA2] = solve_row_agg_abs2(M, N, J, G, R_bar, time_limit, mip_gap);
[FB_milp, tB, infoB] = solve_type_agg_abs(M, N, G, R_bar, ...
    typeValues, typeCounts, typeOfItem, time_limit, mip_gap);


%% ===== 输出 =====
fprintf('\n');
fprintf('M=%d, N=%d, J=%d, K=%d\n', M, N, J, K);

% ---------- (1) 规模对比 ----------
fprintf('\n(1) 规模对比\n');
fprintf('  | %s | %s | %s | %s |\n', ...
    pad_cn('模型', 20, 'l'), ...
    pad_cn('离散变量总数', 14, 'r'), ...
    pad_cn('约束数', 14, 'r'), ...
    pad_cn('非零元数', 14, 'r'))
print_scale_row('传统方法-关闭对称性检测', infoA1.nvars_total,    infoA1.ncon,  infoA1.nnz)
print_scale_row('传统方法-打开对称性检测',     infoA2.nvars_total,   infoA2.ncon,        infoA2.nnz)
print_scale_row('类型聚合',  infoB.nvars_total  ,   infoB.ncon  ,      infoB.nnz)

% ---------- (2) 求解时间对比 ----------
fprintf('\n(2) 求解时间对比\n');
fprintf('  | %s | %s |\n', ...
    pad_cn('模型', 20, 'l'), ...
    pad_cn('时间 (s)', 14, 'r'));
fprintf('  | %s | %s |\n', ...
    pad_cn('传统方法-关闭对称性检测', 20, 'l'), pad_cn(sprintf('%.3f', tA1), 14, 'r'));
fprintf('  | %s | %s |\n', ...
    pad_cn('传统方法-打开对称性检测', 20, 'l'), pad_cn(sprintf('%.3f', tA2), 14, 'r'));
fprintf('  | %s | %s |\n', ...
    pad_cn('类型聚合', 20, 'l'), pad_cn(sprintf('%.3f', tB), 14, 'r'));

% ---------- (3) 求解目标对比 ----------
fprintf('\n(3) 求解目标对比\n');
fprintf('  | %s | %s | %s | \n', ...
    pad_cn('模型', 20, 'l'), ...
    pad_cn('求解目标', 14, 'r'))
fprintf('\n');
fprintf('  | %s | %s | %s | %s |\n', ...
    pad_cn('传统方法-关闭求解器对称性', 20, 'l'), ...
    pad_cn(sprintf('%.6f', FA_milp1), 14, 'r'))
fprintf('\n');
fprintf('  | %s | %s | %s | %s |\n', ...
    pad_cn('传统方法-打开求解器对称性', 20, 'l'), ...
    pad_cn(sprintf('%.6f', FA_milp2), 14, 'r'))
fprintf('\n');
fprintf('  | %s | %s | %s | %s |\n', ...
    pad_cn('类型聚合', 20, 'l'), ...
    pad_cn(sprintf('%.6f', FB_milp), 14, 'r'))
fprintf('\n');

end


%% ========================================================================
function print_scale_row(label, va, vb, ratio_str)
fprintf('  | %s | %s | %s | %s |\n', ...
    pad_cn(label, 20, 'l'), ...
    pad_cn(sprintf('%d', va), 14, 'r'), ...
    pad_cn(sprintf('%d', vb), 14, 'r'), ...
    pad_cn(ratio_str, 8, 'r'));
end


%% ========================================================================
function s = pad_cn(s, w, align)
% 按显示宽度补齐（中文字符算 2，其他算 1）
if nargin < 3, align = 'l'; end
if isnumeric(s), s = num2str(s); end
s = char(s);
dw = 0;
for i = 1:length(s)
    if double(s(i)) > 127
        dw = dw + 2;
    else
        dw = dw + 1;
    end
end
if dw >= w, return; end
pad = repmat(' ', 1, w - dw);
if align == 'r'
    s = [pad, s];
else
    s = [s, pad];
end
end


%% ========================================================================
function [F_milp, t, info] = solve_row_agg_abs1(M, N, J, G, R_bar, tl, mg)
% 传统行聚合模型（绝对值目标）
%   数学模型：min sum_r |sum_j G_j y_{r,j} - R_bar|
%             s.t. sum_r y_{r,j} = 1 (J 条),  sum_j y_{r,j} = N (M 条)
%   求解内部：引入 e_r 线性化

info = struct();
info.nvars_total      = M*J;
info.ncon             = J + M;
info.nnz              = 2*M*J;
nY   = M*J;
nVar = nY + M;
idxY = @(r,j) (r-1)*J + j;
idxE = @(r)   nY + r;

nCon = J + M + 2*M;
nzEst = 2*M*J + 2*M + 2*M*J;
ii = zeros(nzEst,1); jj = zeros(nzEst,1); vv = zeros(nzEst,1);
rhs = zeros(nCon,1); sense = repmat('=', nCon, 1);
nz = 0; con = 0;

% (1) 每模块恰好一行
for j = 1:J
    con = con + 1;
    for r = 1:M
        nz=nz+1; ii(nz)=con; jj(nz)=idxY(r,j); vv(nz)=1;
    end
    rhs(con) = 1;
end
% (2) 每行恰好 N 块
for r = 1:M
    con = con + 1;
    for j = 1:J
        nz=nz+1; ii(nz)=con; jj(nz)=idxY(r,j); vv(nz)=1;
    end
    rhs(con) = N;
end
% (3) 绝对值线性化
for r = 1:M
    con = con + 1;
    for j = 1:J
        nz=nz+1; ii(nz)=con; jj(nz)=idxY(r,j); vv(nz)=G(j);
    end
    nz=nz+1; ii(nz)=con; jj(nz)=idxE(r); vv(nz)=-1;
    rhs(con) = R_bar; sense(con) = '<';
    con = con + 1;
    for j = 1:J
        nz=nz+1; ii(nz)=con; jj(nz)=idxY(r,j); vv(nz)=G(j);
    end
    nz=nz+1; ii(nz)=con; jj(nz)=idxE(r); vv(nz)=1;
    rhs(con) = R_bar; sense(con) = '>';
end

A = sparse(ii(1:nz), jj(1:nz), vv(1:nz), nCon, nVar);
obj = [zeros(nY,1); ones(M,1)];
vtype = [repmat('B',nY,1); repmat('C',M,1)];
lb = zeros(nVar,1);
ub = [ones(nY,1); inf(M,1)];

model = struct('A',A,'obj',obj,'rhs',rhs,'sense',sense, ...
    'vtype',vtype,'lb',lb,'ub',ub,'modelsense','min');
params = struct('OutputFlag',1,'TimeLimit',tl,'MIPGap',mg, ...
    'Threads',0,'Symmetry',0);

tic; result = gurobi(model, params); t = toc;
info.status = result.status;

F_milp = NaN;
if isfield(result,'objval'), F_milp = result.objval; end
end



%% ========================================================================
function [F_milp, t, info] = solve_row_agg_abs2(M, N, J, G, R_bar, tl, mg)
% 传统行聚合模型（绝对值目标）
%   数学模型：min sum_r |sum_j G_j y_{r,j} - R_bar|
%             s.t. sum_r y_{r,j} = 1 (J 条),  sum_j y_{r,j} = N (M 条)
%   求解内部：引入 e_r 线性化

info = struct();
info.nvars_total      = M*J;
info.ncon             = J + M;
info.nnz              = 2*M*J;

nY   = M*J;
nVar = nY + M;
idxY = @(r,j) (r-1)*J + j;
idxE = @(r)   nY + r;

nCon = J + M + 2*M;
nzEst = 2*M*J + 2*M + 2*M*J;
ii = zeros(nzEst,1); jj = zeros(nzEst,1); vv = zeros(nzEst,1);
rhs = zeros(nCon,1); sense = repmat('=', nCon, 1);
nz = 0; con = 0;

% (1) 每模块恰好一行
for j = 1:J
    con = con + 1;
    for r = 1:M
        nz=nz+1; ii(nz)=con; jj(nz)=idxY(r,j); vv(nz)=1;
    end
    rhs(con) = 1;
end
% (2) 每行恰好 N 块
for r = 1:M
    con = con + 1;
    for j = 1:J
        nz=nz+1; ii(nz)=con; jj(nz)=idxY(r,j); vv(nz)=1;
    end
    rhs(con) = N;
end
% (3) 绝对值线性化
for r = 1:M
    con = con + 1;
    for j = 1:J
        nz=nz+1; ii(nz)=con; jj(nz)=idxY(r,j); vv(nz)=G(j);
    end
    nz=nz+1; ii(nz)=con; jj(nz)=idxE(r); vv(nz)=-1;
    rhs(con) = R_bar; sense(con) = '<';
    con = con + 1;
    for j = 1:J
        nz=nz+1; ii(nz)=con; jj(nz)=idxY(r,j); vv(nz)=G(j);
    end
    nz=nz+1; ii(nz)=con; jj(nz)=idxE(r); vv(nz)=1;
    rhs(con) = R_bar; sense(con) = '>';
end

A = sparse(ii(1:nz), jj(1:nz), vv(1:nz), nCon, nVar);
obj = [zeros(nY,1); ones(M,1)];
vtype = [repmat('B',nY,1); repmat('C',M,1)];
lb = zeros(nVar,1);
ub = [ones(nY,1); inf(M,1)];

model = struct('A',A,'obj',obj,'rhs',rhs,'sense',sense, ...
    'vtype',vtype,'lb',lb,'ub',ub,'modelsense','min');
params = struct('OutputFlag',1,'TimeLimit',tl,'MIPGap',mg, ...
    'Threads',0,'Symmetry',2);

tic; result = gurobi(model, params); t = toc;
info.status = result.status;

F_milp = NaN;
if isfield(result,'objval'), F_milp = result.objval; end
end



%% ========================================================================
function [F_milp, t, info] = solve_type_agg_abs(M, N, G, R_bar, ...
    typeValues, typeCounts, typeOfItem, tl, mg)
% 类型聚合模型（绝对值目标）
%   数学模型：min sum_r |sum_k v_k n_{r,k} - R_bar|
%             s.t. sum_k n_{r,k} = N (M 条),  sum_r n_{r,k} = C_k (K 条)
%   求解内部：引入 e_r 线性化

K = numel(typeValues);

info = struct();
info.nvars_total      = M*K;
info.ncon             = M + K;
info.nnz              = 2*M*K;

nInt = M*K;
nVar = nInt + M;
idxN = @(r,k) (r-1)*K + k;
idxE = @(r)   nInt + r;

nCon = M + K + 2*M;
nzEst = 4*M*K + 2*M;
ii = zeros(nzEst,1); jj = zeros(nzEst,1); vv = zeros(nzEst,1);
rhs = zeros(nCon,1); sense = repmat('=', nCon, 1);
nz = 0; con = 0;

% (1) 每行恰好 N 块
for r = 1:M
    con = con + 1;
    for k = 1:K
        nz=nz+1; ii(nz)=con; jj(nz)=idxN(r,k); vv(nz)=1;
    end
    rhs(con) = N;
end
% (2) 每类总数守恒
for k = 1:K
    con = con + 1;
    for r = 1:M
        nz=nz+1; ii(nz)=con; jj(nz)=idxN(r,k); vv(nz)=1;
    end
    rhs(con) = typeCounts(k);
end
% (3) 绝对值线性化
for r = 1:M
    con = con + 1;
    for k = 1:K
        nz=nz+1; ii(nz)=con; jj(nz)=idxN(r,k); vv(nz)=typeValues(k);
    end
    nz=nz+1; ii(nz)=con; jj(nz)=idxE(r); vv(nz)=-1;
    rhs(con) = R_bar; sense(con) = '<';
    con = con + 1;
    for k = 1:K
        nz=nz+1; ii(nz)=con; jj(nz)=idxN(r,k); vv(nz)=typeValues(k);
    end
    nz=nz+1; ii(nz)=con; jj(nz)=idxE(r); vv(nz)=1;
    rhs(con) = R_bar; sense(con) = '>';
end

A = sparse(ii(1:nz), jj(1:nz), vv(1:nz), nCon, nVar);
obj = [zeros(nInt,1); ones(M,1)];
vtype = [repmat('I',nInt,1); repmat('C',M,1)];
lb = zeros(nVar,1);
ub = [repmat(N, nInt, 1); inf(M,1)];

model = struct('A',A,'obj',obj,'rhs',rhs,'sense',sense, ...
    'vtype',vtype,'lb',lb,'ub',ub,'modelsense','min');
params = struct('OutputFlag',1,'TimeLimit',tl,'MIPGap',mg, ...
    'Threads',0,'Symmetry',2);

tic; result = gurobi(model, params); t = toc;
info.status = result.status;

F_milp = NaN; 
if isfield(result,'objval'), F_milp = result.objval; end
end


%% ========================================================================
function [rowOfItem, rowLoads] = reconstruct_row_of_item(M, typeCounts, typeOfItem, nByRow, G)
% 由 n(r,k) 恢复 rowOfItem（同类型按 id 顺序填行）
J = numel(G);
K = numel(typeCounts);
rowOfItem = zeros(J, 1);
rowLoads = zeros(M, 1);
for k = 1:K
    ids = find(typeOfItem == k);
    pos = 1;
    for r = 1:M
        nr = round(nByRow(r, k));
        if nr > 0
            chosen = ids(pos : pos+nr-1);
            rowOfItem(chosen) = r;
            rowLoads(r) = rowLoads(r) + sum(G(chosen));
        end
        pos = pos + nr;
    end
end
end


%% ========================================================================
function [values, counts, typeOfItem] = exact_types(G)
G = G(:);
[values, ~, typeOfItem] = unique(G, 'sorted');
counts = accumarray(typeOfItem, 1, [numel(values), 1]);
values = values(:)';
counts = counts(:)';
end


%% ========================================================================
function G = generate_data_with_K_types(M, N, G0, K_types)
% 生成恰好 K_types 种类型的辐照度数据
J = M*N;
K_types = max(1, round(K_types));
if K_types == 1
    G = G0 * ones(J, 1);
    return;
end
shade_levels = round(linspace(200, 800, K_types - 1));
G = G0 * ones(J, 1);
n_shade = round(0.30 * J);
idx_sh = randperm(J, n_shade);
shade_pool = shade_levels(randi(numel(shade_levels), n_shade, 1));
G(idx_sh) = shade_pool;
for k = 1:numel(shade_levels)
    if ~any(G == shade_levels(k))
        if numel(idx_sh) > 0
            G(idx_sh(1)) = shade_levels(k);
        end
    end
end
end


%% ========================================================================
function out = ternary(cond, a, b)
if cond, out = a; else, out = b; end
end