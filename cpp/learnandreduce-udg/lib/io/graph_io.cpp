/******************************************************************************
 * graph_io.cpp
 * *
 * Source of KaHIP -- Karlsruhe High Quality Partitioning.
 * Christian Schulz <christian.schulz.phone@gmail.com>
 *****************************************************************************/

#include <limits>
#include <sstream>
#include "graph_io.h"

graph_io::graph_io()
{
}

graph_io::~graph_io()
{
}

int graph_io::writeGraphWeighted(graph_access &G, const std::string &filename)
{
        std::ofstream f(filename.c_str());
        f << G.number_of_nodes() << " " << G.number_of_edges() / 2 << " 10" << std::endl;

        forall_nodes(G, node)
        {
                f << G.getNodeWeight(node);
                forall_out_edges(G, e, node)
                {
                        f << " " << (G.getEdgeTarget(e) + 1);
                }
                endfor
                        f
                    << "\n";
        }
        endfor

            f.close();
        return 0;
}

int graph_io::writeGraph(graph_access &G, const std::string &filename)
{
        std::ofstream f(filename.c_str());
        f << G.number_of_nodes() << " " << G.number_of_edges() / 2 << std::endl;

        forall_nodes(G, node)
        {
                forall_out_edges(G, e, node)
                {
                        f << (G.getEdgeTarget(e) + 1) << " ";
                }
                endfor
                        f
                    << "\n";
        }
        endfor

            f.close();
        return 0;
}

int graph_io::readGraphWeighted(graph_access &G, const std::string &filename)
{
        std::string line;

        // open file for reading
        std::ifstream in(filename.c_str());
        if (!in)
        {
                std::cerr << "Error opening " << filename << std::endl;
                return 1;
        }

        auto strip_cr = [](std::string &s)
        {
                if (!s.empty() && s.back() == '\r')
                {
                        s.pop_back();
                }
        };

        bool got_header = false;
        while (std::getline(in, line))
        {
                strip_cr(line);
                if (!line.empty() && line[0] == '%')
                {
                        continue;
                }
                if (line.find_first_not_of(" \t") == std::string::npos)
                {
                        continue;
                }
                got_header = true;
                break;
        }
        if (!got_header)
        {
                std::cerr << "Error: empty METIS graph file (missing header): " << filename << std::endl;
                return 1;
        }

        long long raw_nodes = -1;
        long long raw_edges = -1;
        int ew = 0;
        std::istringstream hdr(line);
        if (!(hdr >> raw_nodes >> raw_edges))
        {
                std::cerr << "Error: malformed METIS header in " << filename << std::endl;
                return 1;
        }
        if (hdr >> ew)
        {
                if (ew != 0 && ew != 1 && ew != 10 && ew != 11)
                {
                        std::cerr << "Error: unsupported METIS format code (" << ew << ") in " << filename << std::endl;
                        return 1;
                }
        }
        else if (!hdr.eof())
        {
                std::cerr << "Error: invalid METIS format token in header of " << filename << std::endl;
                return 1;
        }
        std::string extra_hdr_tok;
        if (hdr >> extra_hdr_tok)
        {
                std::cerr << "Error: unexpected trailing token '" << extra_hdr_tok << "' in METIS header" << std::endl;
                return 1;
        }

        if (raw_nodes < 0 || raw_edges < 0)
        {
                std::cerr << "Error: negative node or edge count in METIS header" << std::endl;
                return 1;
        }

        const long long max_nodes = static_cast<long long>(std::numeric_limits<int>::max()) - 1;
        const long long max_undir_edges = static_cast<long long>(std::numeric_limits<int>::max()) / 2;
        if (raw_nodes > max_nodes || raw_edges > max_undir_edges)
        {
                std::cerr << "The graph is too large. Currently only 32bit supported!" << std::endl;
                return 1;
        }

        const NodeID nmbNodes = static_cast<NodeID>(raw_nodes);
        const EdgeID nmbEdges = static_cast<EdgeID>(raw_edges * 2LL);

        bool read_ew = (ew == 1 || ew == 11);
        bool read_nw = (ew == 10 || ew == 11);

        NodeID node_counter = 0;
        EdgeID edge_counter = 0;
        NodeWeight total_nodeweight = 0;

        G.start_construction(nmbNodes, nmbEdges);

        while (std::getline(in, line))
        {
                strip_cr(line);
                if (!line.empty() && line[0] == '%')
                { // a comment in the file
                        continue;
                }

                if (node_counter >= nmbNodes)
                {
                        std::cerr << "Error: number of vertex lines exceeds declared node count (" << nmbNodes << ")" << std::endl;
                        return 1;
                }

                NodeID node = G.new_node();
                node_counter++;

                std::istringstream ss(line);

                NodeWeight weight = 1;
                if (read_nw)
                {
                        std::string wtok;
                        if (!(ss >> wtok))
                        {
                                std::cerr << "Error: missing node weight on vertex " << (node + 1) << std::endl;
                                return 1;
                        }
                        if (!wtok.empty() && wtok[0] == '-')
                        {
                                std::cerr << "Error: negative node weight '" << wtok << "' on vertex " << (node + 1) << std::endl;
                                return 1;
                        }
                        unsigned long long raw_weight = 0;
                        std::istringstream wparse(wtok);
                        if (!(wparse >> raw_weight) || !wparse.eof())
                        {
                                std::cerr << "Error: invalid node weight '" << wtok << "' on vertex " << (node + 1) << std::endl;
                                return 1;
                        }
                        if (raw_weight > static_cast<unsigned long long>(std::numeric_limits<NodeWeight>::max()))
                        {
                                std::cerr << "Error: node weight exceeds NodeWeight capacity on vertex " << (node + 1) << std::endl;
                                return 1;
                        }
                        weight = static_cast<NodeWeight>(raw_weight);
                        if (weight > std::numeric_limits<NodeWeight>::max() - total_nodeweight)
                        {
                                std::cerr << "The sum of the node weights is too large (it exceeds the node weight type)." << std::endl;
                                std::cerr << "Use 64 Bit Node Weights." << std::endl;
                                return 1;
                        }
                        total_nodeweight += weight;
                }
                G.setNodeWeight(node, weight);

                long long raw_target = 0;
                while (ss >> raw_target)
                {
                        if (raw_target < 1 || raw_target > static_cast<long long>(nmbNodes))
                        {
                                std::cerr << "Error: edge target " << raw_target << " out of range [1, " << nmbNodes
                                          << "] on vertex " << (node + 1) << std::endl;
                                return 1;
                        }
                        NodeID target_id = static_cast<NodeID>(raw_target - 1);
                        if (target_id == node)
                        {
                                std::cerr << "The graph file contains self-loops on vertex " << (node + 1)
                                          << ". This is not supported. Please remove them from the file." << std::endl;
                                return 1;
                        }

                        EdgeWeight edge_weight = 1;
                        if (read_ew)
                        {
                                long long raw_ew = 0;
                                if (!(ss >> raw_ew) ||
                                    raw_ew < static_cast<long long>(std::numeric_limits<EdgeWeight>::min()) ||
                                    raw_ew > static_cast<long long>(std::numeric_limits<EdgeWeight>::max()))
                                {
                                        std::cerr << "Error: missing or out-of-range edge weight on vertex " << (node + 1) << std::endl;
                                        return 1;
                                }
                                edge_weight = static_cast<EdgeWeight>(raw_ew);
                        }
                        if (edge_counter >= nmbEdges)
                        {
                                std::cerr << "Error: directed edge count exceeds header capacity (" << nmbEdges
                                          << ") on vertex " << (node + 1) << std::endl;
                                return 1;
                        }
                        edge_counter++;
                        EdgeID e = G.new_edge(node, target_id);
                        G.setEdgeWeight(e, edge_weight);
                }

                if (!ss.eof())
                {
                        std::cerr << "Error: malformed token in adjacency list of vertex " << (node + 1) << std::endl;
                        return 1;
                }
        }

        if (edge_counter != nmbEdges)
        {
                std::cerr << "number of specified edges mismatch" << std::endl;
                std::cerr << edge_counter << " " << nmbEdges << std::endl;
                return 1;
        }

        if (node_counter != nmbNodes)
        {
                std::cerr << "number of specified nodes mismatch" << std::endl;
                std::cerr << node_counter << " " << nmbNodes << std::endl;
                return 1;
        }

        G.finish_construction();
        return 0;
}

void graph_io::writeMWIS(graph_access &G, const std::string &filename)
{
        std::ofstream f(filename.c_str());
        std::cout << "writing MWIS to " << filename << " ... " << std::endl;

        forall_nodes(G, node)
        {
                f << G.getPartitionIndex(node) << "\n";
        }
        endfor

            f.close();
}
