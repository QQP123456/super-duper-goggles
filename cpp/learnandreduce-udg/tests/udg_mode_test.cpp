#include "reduce_algorithm.h"
#include "configuration_reduction.h"
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>

static void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

static void build(graph_access &g, const std::vector<NodeWeight> &weights,
                  const std::vector<std::pair<NodeID, NodeID>> &edges) {
    std::vector<std::vector<NodeID>> adjacency(weights.size());
    for (auto edge : edges) {
        adjacency[edge.first].push_back(edge.second);
        adjacency[edge.second].push_back(edge.first);
    }
    g.start_construction(weights.size(), 2 * edges.size());
    for (NodeID u = 0; u < weights.size(); ++u) {
        g.new_node(); g.setNodeWeight(u, weights[u]);
        std::sort(adjacency[u].begin(), adjacency[u].end());
        for (auto v : adjacency[u]) {
            auto e = g.new_edge(u, v); g.setEdgeWeight(e, 1);
        }
    }
    g.finish_construction();
}

static NodeWeight optimum(graph_access &g, std::vector<bool> &solution) {
    const NodeID n = g.number_of_nodes();
    require(n < 20, "Test graph too large for enumeration");
    uint64_t best_mask = 0;
    NodeWeight best = 0;
    for (uint64_t mask = 0; mask < (uint64_t(1) << n); ++mask) {
        NodeWeight weight = 0; bool valid = true;
        for (NodeID u = 0; u < n && valid; ++u) if (mask & (uint64_t(1) << u)) {
            weight += g.getNodeWeight(u);
            for (EdgeID e = g.get_first_edge(u); e < g.get_first_invalid_edge(u); ++e)
                if (mask & (uint64_t(1) << g.getEdgeTarget(e))) { valid = false; break; }
        }
        if (valid && weight > best) { best = weight; best_mask = mask; }
    }
    solution.assign(n, false);
    for (NodeID u = 0; u < n; ++u) solution[u] = (best_mask >> u) & 1;
    return best;
}

static ReductionConfig baseline() {
    ReductionConfig c{};
    configuration_reduction().all_reductions(c);
    c.preserve_udg = true;
    c.setGNNFilterStyle("never");
    c.time_limit = 10; c.subgraph_time_limit = 0.2;
    return c;
}

static void check(graph_access &g, ReductionConfig c) {
    std::vector<bool> unused, reduced_solution, lifted(g.number_of_nodes(), false);
    const NodeWeight expected = optimum(g, unused);
    reduce_algorithm reducer(g, c);
    auto &kernel = reducer.kernelize();
    reducer.verify_induced_kernel();
    const NodeWeight reduced = optimum(kernel, reduced_solution);
    require(expected == reduced + reducer.get_current_is_weight(), "Optimal weight plus offset mismatch");
    const NodeWeight recovered = reducer.lift_solution(reduced_solution, lifted);
    require(recovered == expected, "Lifted weight mismatch");
    NodeWeight actual = 0;
    for (NodeID u = 0; u < g.number_of_nodes(); ++u) if (lifted[u]) {
        actual += g.getNodeWeight(u);
        for (EdgeID e = g.get_first_edge(u); e < g.get_first_invalid_edge(u); ++e)
            require(!lifted[g.getEdgeTarget(e)], "Lifted solution has adjacent vertices");
    }
    require(actual == recovered, "Returned weight disagrees with actual lifted vertices");
}

static ReductionConfig fold2_only(bool preserve) {
    auto c = baseline(); c.preserve_udg = preserve;
    c.disable_neighborhood = c.disable_fold1 = c.disable_simplicial_vertex = true;
    c.disable_domination = c.disable_single_edge = c.disable_extended_single_edge = true;
    c.disable_twin = c.disable_extended_twin = c.disable_funnel = true;
    c.disable_clique_neighborhood_fast = c.disable_extended_domination = true;
    c.disable_unconfined = c.disable_critical_set = c.disable_blow_up = true;
    c.disable_struction_decrease = c.disable_struction_plateau = true;
    c.disable_extended_domination_reverse = c.disable_generalized_fold = true;
    c.disable_heavy_set = c.disable_heavy_set3 = c.disable_cut_vertex = true;
    return c;
}

int main() {
    try {
        // These edges are exactly the UDG coordinates in the audit counterexample.
        const std::vector<std::pair<NodeID, NodeID>> star_edges = {
            {0,1},{0,2},{1,3},{1,4},{1,5},{2,6},{2,7},{2,8}};
        graph_access bad;
        build(bad, std::vector<NodeWeight>(9, 1), star_edges);
        auto unsafe = fold2_only(false);
        reduce_algorithm original(bad, unsafe);
        auto &bad_kernel = original.kernelize();
        require(bad_kernel.number_of_nodes() == 7 && bad_kernel.number_of_edges() == 12,
                "Original fold2 did not produce the K1,6 regression case");
        bool rejected = false;
        try { original.verify_induced_kernel(); } catch (const std::runtime_error &) { rejected = true; }
        require(rejected, "Topology validator did not reject the rewired kernel");
        graph_access safe;
        build(safe, std::vector<NodeWeight>(9, 1), star_edges);
        auto safe_config = fold2_only(true);
        // A later preset attempts to re-enable blow-up; constructor must override it.
        configuration_reduction().cyclicStrong(safe_config);
        check(safe, safe_config);
        std::cout << "PASS fold2 rewiring regression and preset override" << std::endl;

        // Degree-two weighted triangle branches must remain enabled and reduce.
        for (auto weights : {std::vector<NodeWeight>{2,4,1}, std::vector<NodeWeight>{1,4,3}}) {
            graph_access triangle;
            build(triangle, weights, {{0,1},{0,2},{1,2}});
            check(triangle, fold2_only(true));
        }
        graph_access empty; build(empty, {}, {}); check(empty, baseline());
        graph_access leaf; build(leaf, {1,5,2}, {{0,1},{1,2}}); check(leaf, baseline());
        graph_access twins; build(twins, {1,1,5,5}, {{0,2},{0,3},{1,2},{1,3}}); check(twins, baseline());
        for (int i=0; i<2; ++i) {
            graph_access cycle;
            build(cycle,{1,1,1,1,1,1},{{0,1},{1,2},{2,3},{3,4},{4,5},{5,0}});
            auto c=baseline(); c.udg_full_sweeps=true;
            check(cycle,c);
        }

        // Deterministic small UDGs: exact enumeration on both original and kernel.
        std::mt19937 rng(20261019);
        for (int sample = 0; sample < 40; ++sample) {
            const NodeID n = 6 + sample % 9;
            std::vector<std::pair<int,int>> points;
            std::vector<NodeWeight> weights;
            for (NodeID u = 0; u < n; ++u) {
                points.push_back({int(rng()%41), int(rng()%41)});
                weights.push_back(sample % 2 ? 1 + rng()%7 : 1);
            }
            std::vector<std::pair<NodeID,NodeID>> edges;
            const int radius = 8 + sample % 15;
            for (NodeID u = 0; u < n; ++u) for (NodeID v = u+1; v < n; ++v) {
                int dx = points[u].first-points[v].first, dy = points[u].second-points[v].second;
                if (dx*dx+dy*dy <= radius*radius) edges.push_back({u,v});
            }
            graph_access g; build(g, weights, edges);
            auto c=baseline(); c.udg_full_sweeps = sample%2==0;
            check(g, c);
        }
        std::cout << "PASS 40 random UDGs and 5 targeted graphs: induced topology, exact optimum, lifting\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "FAIL: " << error.what() << '\n'; return 1;
    }
}
