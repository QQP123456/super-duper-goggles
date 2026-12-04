#include "reduce_algorithm.h"
#include "configuration_reduction.h"
#include "graph_io.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <random>
#include <set>
#include <stdexcept>

static void require(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}

static NodeWeight exact(graph_access &g, std::vector<bool> &solution) {
    const unsigned n = g.number_of_nodes();
    require(n <= 20, "Exact check limited to 20 vertices");
    std::vector<uint32_t> adjacency(n, 0);
    for (NodeID u=0; u<n; ++u)
        for (EdgeID e=g.get_first_edge(u); e<g.get_first_invalid_edge(u); ++e)
            adjacency[u] |= uint32_t(1) << g.getEdgeTarget(e);
    const uint32_t count = uint32_t(1) << n;
    std::vector<unsigned char> independent(count, 0);
    std::vector<NodeWeight> weights(count, 0);
    independent[0] = 1;
    NodeWeight best=0; uint32_t best_mask=0;
    for (uint32_t mask=1; mask<count; ++mask) {
        const unsigned u=__builtin_ctz(mask);
        const uint32_t rest=mask&(mask-1);
        if (independent[rest] && !(adjacency[u]&rest)) {
            independent[mask]=1;
            weights[mask]=weights[rest]+g.getNodeWeight(u);
            if (weights[mask]>best) { best=weights[mask]; best_mask=mask; }
        }
    }
    solution.assign(n, false);
    for (unsigned u=0; u<n; ++u) solution[u]=(best_mask>>u)&1;
    return best;
}

int main(int argc, char **argv) {
    if (argc<2) { std::cerr << "Usage: udg_benchmark OUTPUT_DIRECTORY [count=1000]\n"; return 2; }
    const std::string directory=argv[1];
    const int count=argc>2 ? std::stoi(argv[2]) : 1000;
    if (count<1 || count>1000) return 2;
    std::ofstream csv(directory+"/results.csv");
    require(bool(csv), "Cannot write results.csv");
    csv << "case_id,seed,n,target_degree,weight_mode,radius_scaled,m,actual_degree,kernel_n,kernel_m,vertex_reduction,edge_reduction,offset,reduction_seconds,timeout,geometry_ok,exact_checked,optimum_ok,lifting_ok,status\n";
    const unsigned sizes[]={20,50,100,200,500};
    const unsigned degrees[]={4,8,16,32};
    int failed=0;
    for (int sample=0; sample<count; ++sample) {
        const int group=sample%40;
        const unsigned n=sizes[group/8], degree=degrees[(group/2)%4];
        const bool weighted=group%2;
        const uint32_t seed=2026101900u+sample;
        const int64_t radius=int64_t(std::sqrt(double(degree)/(3.14159265358979323846*(n-1)))*1000000);
        std::string prefix=directory+"/case_"+std::to_string(sample);
        std::cout << "START " << sample << " n=" << n << " degree_parameter=" << degree << std::endl;
        try {
            std::mt19937 rng(seed);
            std::set<std::pair<int,int>> used;
            std::vector<std::pair<int,int>> points;
            std::vector<NodeWeight> weights;
            std::ofstream coords(prefix+".coordinates.csv");
            coords << "vertex,x_scaled,y_scaled,weight\n";
            for (unsigned u=0; u<n; ++u) {
                std::pair<int,int> p;
                do { p={int(rng()%1000001),int(rng()%1000001)}; } while (!used.insert(p).second);
                points.push_back(p);
                const unsigned draw=rng()%10; // consume equally for both weight modes
                weights.push_back(weighted ? 1+draw : 1);
                coords << u+1 << ',' << p.first << ',' << p.second << ',' << weights.back() << '\n';
            }
            require(bool(coords), "Coordinate file write failed");
            std::vector<std::vector<NodeID>> adjacency(n);
            for (unsigned u=0; u<n; ++u) for (unsigned v=u+1; v<n; ++v) {
                const int64_t dx=int64_t(points[u].first)-points[v].first;
                const int64_t dy=int64_t(points[u].second)-points[v].second;
                if (dx*dx+dy*dy<=radius*radius) { adjacency[u].push_back(v); adjacency[v].push_back(u); }
            }
            unsigned arcs=0; for (auto &row:adjacency) arcs+=row.size();
            graph_access g; g.start_construction(n,arcs);
            for (unsigned u=0; u<n; ++u) {
                g.new_node(); g.setNodeWeight(u,weights[u]);
                for (auto v:adjacency[u]) { auto e=g.new_edge(u,v); g.setEdgeWeight(e,1); }
            }
            g.finish_construction();
            graph_io::writeGraphWeighted(g,prefix+".graph");
            ReductionConfig c{};
            configuration_reduction().all_reductions(c);
            c.preserve_udg=true; c.setGNNFilterStyle("never");
            c.seed=seed;
            c.time_limit=1.0; c.subgraph_time_limit=0.01;
            const auto begin=std::chrono::steady_clock::now();
            reduce_algorithm reducer(g,c);
            auto &kernel=reducer.kernelize();
            const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
            const unsigned k=kernel.number_of_nodes(), km=kernel.number_of_edges()/2;
            const auto &mapping=reducer.get_kernel_mapping();
            // Independent check against the original integer coordinates, including nonedges.
            std::vector<std::vector<unsigned char>> kernel_adj(k,std::vector<unsigned char>(k,0));
            for (unsigned u=0; u<k; ++u)
                for (EdgeID e=kernel.get_first_edge(u); e<kernel.get_first_invalid_edge(u); ++e)
                    kernel_adj[u][kernel.getEdgeTarget(e)]=1;
            for (unsigned u=0; u<k; ++u) for (unsigned v=u+1; v<k; ++v) {
                const auto &a=points[mapping[u]], &b=points[mapping[v]];
                const int64_t dx=int64_t(a.first)-b.first,dy=int64_t(a.second)-b.second;
                const bool expected=dx*dx+dy*dy<=radius*radius;
                require(bool(kernel_adj[u][v])==expected && bool(kernel_adj[v][u])==expected,
                        "Kernel disagrees with inherited UDG coordinates");
            }
            graph_io::writeGraphWeighted(kernel,prefix+".kernel_graph");
            reducer.write_kernel_metadata(prefix);
            const NodeWeight offset=reducer.get_current_is_weight();
            const bool timeout=reducer.timeout;
            bool exact_ok=false, lift_ok=false;
            if (n<=20) {
                std::vector<bool> ignored,reduced_solution,full_solution(n,false);
                const auto before=exact(g,ignored), after=exact(kernel,reduced_solution);
                require(before==offset+after,"Exact optimum relation failed"); exact_ok=true;
                const auto lifted=reducer.lift_solution(reduced_solution,full_solution);
                NodeWeight sum=0;
                for (unsigned u=0; u<n; ++u) if (full_solution[u]) {
                    sum+=weights[u];
                    for (auto v:adjacency[u]) require(!full_solution[v],"Lifted solution has an edge");
                }
                require(lifted==before && sum==before,"Lifted optimum weight failed"); lift_ok=true;
            }
            csv << sample << ',' << seed << ',' << n << ',' << degree << ',' << (weighted?"weighted":"unit")
                << ',' << radius << ',' << arcs/2 << ',' << double(arcs)/n << ',' << k << ',' << km
                << ',' << double(n-k)/n << ',' << (arcs ? 1.0-double(2*km)/arcs : 0.0)
                << ',' << offset << ',' << std::setprecision(9) << seconds << ',' << timeout << ",1,"
                << (n<=20) << ',' << exact_ok << ',' << lift_ok << ",ok\n";
        } catch (const std::exception &error) {
            ++failed;
            csv << sample << ',' << seed << ',' << n << ',' << degree << ',' << (weighted?"weighted":"unit")
                << ',' << radius << ",,,,,,,,,,,,,,failed\n";
            std::ofstream(prefix+".error.txt") << error.what() << '\n';
            std::cerr << "FAILED " << sample << ": " << error.what() << std::endl;
        }
        csv.flush();
        require(bool(csv), "Results file write failed");
    }
    std::cout << "FINISHED cases=" << count << " failed=" << failed << std::endl;
    return failed ? 1 : 0;
}
