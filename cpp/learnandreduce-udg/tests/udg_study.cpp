// Reproducible paired 400-800 vertex study. All experiment data are CSV.
#include "reduce_algorithm.h"
#include "configuration_reduction.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>

static void check(bool ok,const char *message) { if(!ok) throw std::runtime_error(message); }
static std::string number(double x) { std::ostringstream s; s<<std::setprecision(12)<<x; return s.str(); }
static void csv_row(std::ofstream &out,const std::vector<std::string> &row) {
    for(size_t i=0;i<row.size();++i) {
        if(i) out<<',';
        out<<'"'; for(char c:row[i]) { if(c=='"') out<<'"'; out<<c; } out<<'"';
    }
    out<<'\n'; out.flush(); check(bool(out),"CSV write failure");
}

// Exact enumeration is deliberately limited to small kernels.
static NodeWeight kernel_solution(graph_access &g,std::vector<bool> &solution,bool &proved) {
    unsigned n=g.number_of_nodes(); solution.assign(n,false); proved=n<=20;
    if(proved) {
        std::vector<uint32_t> adj(n,0);
        for(unsigned u=0;u<n;++u) for(EdgeID e=g.get_first_edge(u);e<g.get_first_invalid_edge(u);++e)
            adj[u]|=uint32_t(1)<<g.getEdgeTarget(e);
        uint32_t count=uint32_t(1)<<n,bestmask=0;
        std::vector<unsigned char> valid(count,0); valid[0]=1;
        std::vector<NodeWeight> weights(count,0); NodeWeight best=0;
        for(uint32_t mask=1;mask<count;++mask) {
            unsigned u=__builtin_ctz(mask); uint32_t rest=mask&(mask-1);
            if(valid[rest] && !(adj[u]&rest)) {
                valid[mask]=1; weights[mask]=weights[rest]+g.getNodeWeight(u);
                if(weights[mask]>best) { best=weights[mask];bestmask=mask; }
            }
        }
        for(unsigned u=0;u<n;++u) solution[u]=(bestmask>>u)&1;
        return best;
    }
    std::vector<unsigned> order(n); std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[&](unsigned a,unsigned b) {
        uint64_t da=g.get_first_invalid_edge(a)-g.get_first_edge(a)+1;
        uint64_t db=g.get_first_invalid_edge(b)-g.get_first_edge(b)+1;
        uint64_t lhs=g.getNodeWeight(a)*db,rhs=g.getNodeWeight(b)*da;
        return lhs!=rhs ? lhs>rhs : a<b;
    });
    std::vector<bool> blocked(n,false); NodeWeight weight=0;
    for(auto u:order) if(!blocked[u]) {
        solution[u]=true;weight+=g.getNodeWeight(u);blocked[u]=true;
        for(EdgeID e=g.get_first_edge(u);e<g.get_first_invalid_edge(u);++e) blocked[g.getEdgeTarget(e)]=true;
    }
    return weight;
}

int main(int argc,char **argv) {
    if(argc<2) { std::cerr<<"Usage: udg_study ROOT [count=1000] [start=0]\n";return 2; }
    const std::string root=argv[1]; const int count=argc>2?std::stoi(argv[2]):1000;
    const int start=argc>3?std::stoi(argv[3]):0;
    if(count<1 || start<0 || start+count>1000) return 2;
    const std::string batch=argc>3?"/batches/":"/";
    const std::string suffix=argc>3?"_"+std::to_string(start):"";
    std::ofstream results(root+"/data"+batch+"results"+suffix+".csv");
    check(bool(results),"Create output directories before running");
    csv_row(results,{"case_id","pair_id","seed","n","density_parameter","weight_mode","radius_scaled","input_edges","actual_degree","kernel_n","kernel_edges","vertex_reduction","edge_reduction","offset","reduction_seconds","timeout","stable","sweeps","geometry_ok","kernel_solution_weight","lifted_weight","lift_ok","kernel_solver","kernel_optimum_proved","original_optimum_proved","status","error"});
    std::ofstream settings(root+"/data"+batch+"settings"+suffix+".csv");
    settings<<"key,value\nrun_date,2026-10-19\nupstream_commit,7b81f835e65cdd7f1423a5a6f0510926f1ae3a8b\nbuild,"
#ifdef NDEBUG
        <<"Release"
#else
        <<"Debug"
#endif
        <<"\nseed_base,2026102100\ncount,"<<count<<"\nfull_sweeps,1\nper_graph_seconds,5\nsubgraph_seconds,0.01\nsubgraph_node_limit,128\ngnn_filter,never\ncoordinate_scale,1000000\npaired_topology,1\nweighted_range,1-10\n";
    const unsigned sizes[]={400,500,600,700,800},densities[]={4,8,16,32};
    unsigned failures=0;
    for(int sample=start;sample<start+count;++sample) {
        int group=sample%40; unsigned n=sizes[group/8],d=densities[(group/2)%4]; bool weighted=group%2;
        unsigned pair=sample/2,seed=2026102100u+pair;
        int64_t radius=int64_t(std::sqrt(double(d)/(3.14159265358979323846*(n-1)))*1000000);
        std::string name="case_"+std::to_string(sample);
        std::vector<std::string> row(27,"");
        row[0]=std::to_string(sample);row[1]=std::to_string(pair);row[2]=std::to_string(seed);
        row[3]=std::to_string(n);row[4]=std::to_string(d);row[5]=weighted?"weighted":"unit";row[6]=std::to_string(radius);
        std::cout<<"START "<<sample<<" n="<<n<<" weight="<<row[5]<<std::endl;
        try {
            std::mt19937 rng(seed);std::set<std::pair<int,int>> used;
            std::vector<std::pair<int,int>> points;std::vector<NodeWeight> weights;
            std::ofstream vertices(root+"/data/inputs/"+name+".vertices.csv"),edges(root+"/data/inputs/"+name+".edges.csv");
            vertices<<"vertex,x_scaled,y_scaled,weight\n";edges<<"source,target\n";
            for(unsigned u=0;u<n;++u) {
                std::pair<int,int> p;
                do { p={int(rng()%1000001),int(rng()%1000001)}; } while(!used.insert(p).second);
                points.push_back(p);unsigned draw=rng()%10;weights.push_back(weighted?1+draw:1);
                vertices<<u+1<<','<<p.first<<','<<p.second<<','<<weights.back()<<'\n';
            }
            std::vector<std::vector<unsigned>> adj(n);unsigned arcs=0;
            for(unsigned u=0;u<n;++u) for(unsigned v=u+1;v<n;++v) {
                int64_t dx=int64_t(points[u].first)-points[v].first,dy=int64_t(points[u].second)-points[v].second;
                if(dx*dx+dy*dy<=radius*radius) { adj[u].push_back(v);adj[v].push_back(u);arcs+=2;edges<<u+1<<','<<v+1<<'\n'; }
            }
            vertices.flush();edges.flush();check(bool(vertices)&&bool(edges),"Input CSV write failed");
            row[7]=std::to_string(arcs/2);row[8]=number(double(arcs)/n);
            graph_access g;g.start_construction(n,arcs);
            for(unsigned u=0;u<n;++u) {
                g.new_node();g.setNodeWeight(u,weights[u]);
                for(auto v:adj[u]) { auto e=g.new_edge(u,v);g.setEdgeWeight(e,1); }
            }
            g.finish_construction();ReductionConfig c{};configuration_reduction().all_reductions(c);
            c.preserve_udg=true;c.udg_full_sweeps=true;c.setGNNFilterStyle("never");c.seed=seed;
            c.time_limit=5;c.subgraph_time_limit=0.01;
            auto begin=std::chrono::steady_clock::now();reduce_algorithm reducer(g,c);auto &kernel=reducer.kernelize();
            double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
            unsigned k=kernel.number_of_nodes(),km=kernel.number_of_edges()/2;auto mapping=reducer.get_kernel_mapping();
            NodeWeight offset=reducer.get_current_is_weight();
            row[9]=std::to_string(k);row[10]=std::to_string(km);row[11]=number(double(n-k)/n);
            row[12]=number(arcs?1.-double(km*2)/arcs:0.);row[13]=std::to_string(offset);row[14]=number(seconds);
            row[15]=reducer.timeout?"1":"0";row[16]=reducer.udg_stable?"1":"0";row[17]=std::to_string(reducer.udg_sweeps);
            std::vector<std::vector<unsigned char>> ka(k,std::vector<unsigned char>(k,0));
            std::ofstream kv(root+"/data/kernels/"+name+".vertices.csv"),ke(root+"/data/kernels/"+name+".edges.csv");
            kv<<"vertex,original_vertex,x_scaled,y_scaled,weight\n";ke<<"source,target\n";
            for(unsigned u=0;u<k;++u) {
                const auto &p=points[mapping[u]];
                kv<<u+1<<','<<mapping[u]+1<<','<<p.first<<','<<p.second<<','<<kernel.getNodeWeight(u)<<'\n';
                for(EdgeID e=kernel.get_first_edge(u);e<kernel.get_first_invalid_edge(u);++e) {
                    unsigned v=kernel.getEdgeTarget(e);ka[u][v]=1;if(u<v)ke<<u+1<<','<<v+1<<'\n';
                }
            }
            for(unsigned u=0;u<k;++u)for(unsigned v=u+1;v<k;++v) {
                int64_t dx=int64_t(points[mapping[u]].first)-points[mapping[v]].first;
                int64_t dy=int64_t(points[mapping[u]].second)-points[mapping[v]].second;
                bool expected=dx*dx+dy*dy<=radius*radius;
                check(bool(ka[u][v])==expected && bool(ka[v][u])==expected,"UDG coordinate check failed");
            }
            row[18]="1";kv.flush();ke.flush();check(bool(kv)&&bool(ke),"Kernel CSV write failed");
            reducer.write_rule_statistics(root+"/data/rules/"+name+".csv");
            std::vector<bool> reduced,full(n,false);bool proved=false;
            NodeWeight kernel_weight=kernel_solution(kernel,reduced,proved);
            std::ofstream ks(root+"/data/solutions/"+name+".kernel.csv");ks<<"vertex,selected,weight\n";
            for(unsigned u=0;u<k;++u) ks<<u+1<<','<<reduced[u]<<','<<kernel.getNodeWeight(u)<<'\n';
            NodeWeight lifted=reducer.lift_solution(reduced,full),sum=0;
            std::ofstream fs(root+"/data/solutions/"+name+".lifted.csv");fs<<"vertex,selected,weight\n";
            for(unsigned u=0;u<n;++u) {
                fs<<u+1<<','<<full[u]<<','<<weights[u]<<'\n';
                if(full[u]) { sum+=weights[u];for(auto v:adj[u])check(!full[v],"Lifted solution is not independent"); }
            }
            check(lifted==sum && sum==offset+kernel_weight,"Lifted objective plus offset mismatch");
            ks.flush();fs.flush();check(bool(ks)&&bool(fs),"Solution CSV write failed");
            row[19]=std::to_string(kernel_weight);row[20]=std::to_string(lifted);row[21]="1";
            row[22]=proved?"exact_kernel":"greedy_feasible";row[23]=proved?"1":"0";
            // No independent exact solve of the original 400-800 vertex graph.
            row[24]="0";row[25]="ok";
        } catch(const std::exception &e) { ++failures;row[25]="failed";row[26]=e.what();std::cerr<<"FAILED "<<sample<<": "<<e.what()<<std::endl; }
        csv_row(results,row);
    }
    std::cout<<"FINISHED count="<<count<<" failed="<<failures<<std::endl;return failures?1:0;
}
