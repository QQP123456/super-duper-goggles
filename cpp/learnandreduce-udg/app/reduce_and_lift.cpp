
#include <stdio.h>
#include <cstdio>
#include <string.h>
#include <sstream>
#include <iostream>
#include <argtable3.h>
#include <algorithm>
#include <fstream>
#include <chrono>
#include <random>

#include "timer.h"
#include "log.h"
#include "graph_access.h"
#include "graph_io.h"
#include "cout_handler.h"
#include "reduction_config.h"
#include "parse_parameters.h"
#include "reduce_algorithm.h"
#include "solution_check.h"
#include "graph_operations.h"

int main(int argn, char **argv)
{
    log::instance()->restart_total_timer();

    ReductionConfig config{};
    ReductionArguments arguments(argn, argv);
    int ret_code = arguments.setConfig(config);
    if (ret_code)
        return 0;

    // read and set the graph
    std::string graph_filepath = config.graph_filename;
    std::string solution_filepath;
    config.graph_filename = graph_filepath.substr(graph_filepath.find_last_of('/') + 1);
    std::string path = graph_filepath.substr(0, graph_filepath.find_last_of('/'));
    std::string name = config.graph_filename.substr(0, config.graph_filename.find_last_of('.'));
    config.graph_filename = name;
    std::string path_and_file = graph_filepath.substr(0, graph_filepath.find_last_of('-'));
    log::instance()->set_config(config);
    config.solution_from_file = true;
    if (config.kernel_filename.empty())
    {
        std::cout <<  "Please provide a reduced instance file name using --kernel=<file_name> and run again." << std::endl;
        exit(-1);
    }
        

    graph_access G;
    graph_operations go;
    if (graph_io::readGraphWeighted(G, graph_filepath) != 0)
    {
        std::cerr << "Error: failed to load METIS graph: " << graph_filepath << std::endl;
        return 1;
    }
    go.assign_weights(G, config);
    log::instance()->set_graph(G);

    if (config.verbose)
    {
        log::instance()->print_reduction_title();
        log::instance()->print_config();
        log::instance()->print_graph();
    }
    else
    {
        config.print_reduction_info = false;
    }

    reduce_algorithm reducer(G, config);
    timer t;

    graph_access &g = reducer.kernelize();
    double time = t.elapsed();
    if (config.verbose)
    {
        log::instance()->print_full_reduction(config, time, reducer.get_current_is_weight(), g.number_of_nodes(), g.number_of_edges() / 2);
    }

    // Write empty kernels too, so an earlier output cannot be mistaken for this run.
    {
        go.writeGraphWeighted(g, config.kernel_filename + ".kernel_graph");
        if (config.preserve_udg) reducer.write_kernel_metadata(config.kernel_filename);
        // go.writeGraphWeighted_to_csv(g, config.kernel_filename + ".csv");
        // go.writeWeights_to_csv(g, config.kernel_filename + "_weight.csv");

        // Bridge handshake: written atomically *after* the kernel files are complete,
        // so an external controller can tell "kernel ready, process is waiting for a
        // solution" from "still reducing". The recovery stack lives only in this
        // process; this marker serializes nothing and must not be used for offline lift.
        {
            const std::string ready_tmp = config.kernel_filename + ".ready.json.tmp";
            const std::string ready_final = config.kernel_filename + ".ready.json";
            std::ofstream ready(ready_tmp.c_str(), std::ios::trunc);
            if (!ready) { std::cerr << "Cannot write ready marker " << ready_tmp << "\n"; return 1; }
            ready << "{\n"
                  << "  \"stage\": \"kernel_ready\",\n"
                  << "  \"kernel_vertices\": " << g.number_of_nodes() << ",\n"
                  << "  \"kernel_edges\": " << g.number_of_edges() / 2 << ",\n"
                  << "  \"original_vertices\": " << G.number_of_nodes() << ",\n"
                  << "  \"offset\": " << reducer.get_current_is_weight() << ",\n"
                  << "  \"preserve_udg\": " << (config.preserve_udg ? "true" : "false") << ",\n"
                  << "  \"mapping_index_base\": 1,\n"
                  << "  \"awaiting_external_solution\": " << (g.number_of_nodes() > 0 ? "true" : "false") << ",\n"
                  << "  \"weights_may_change\": true\n"
                  << "}\n";
            ready.flush();
            if (!ready) { std::cerr << "Failed writing ready marker\n"; return 1; }
            ready.close();
            if (std::rename(ready_tmp.c_str(), ready_final.c_str()) != 0)
            {
                std::cerr << "Failed to publish ready marker " << ready_final << "\n";
                return 1;
            }
        }
    }

    std::vector<bool> reduced_solution(g.number_of_nodes(), false);
    bool computed_reduced_solution = false;
    if (g.number_of_nodes() > 0)
    {
        std::cout << "Please give the path to a solution for the reduced graph "<< config.kernel_filename <<".kernel_graph... " << std::endl;
        // Read the whole line so paths containing spaces are not truncated.
        if (!std::getline(std::cin >> std::ws, solution_filepath))
        {
            std::cerr << "Invalid kernel solution: no path given (stdin closed).\n";
            return 1;
        }
        while (!solution_filepath.empty() &&
               (solution_filepath.back() == '\r' || solution_filepath.back() == ' '))
            solution_filepath.pop_back();
        if (solution_filepath.empty())
        {
            std::cerr << "Invalid kernel solution: empty path.\n";
            return 1;
        }

        computed_reduced_solution = graph_io::readVector<bool>(reduced_solution, solution_filepath);
        if (!computed_reduced_solution) {
            std::cerr << "Invalid kernel solution: expected one 0/1 per kernel vertex.\n";
            return 1;
        }
    }

    if (g.number_of_nodes() == 0 || computed_reduced_solution)
    {
        std::vector<bool> full_solution(G.number_of_nodes(), false);
        NodeWeight solution_weight = reducer.lift_solution(reduced_solution, full_solution);

        if (config.write_solution)
            graph_io::writeVector(full_solution, config.output_filename);

        if (config.verbose)
            std::cout << "final solution weight is \t\t" << solution_weight << std::endl;

        log::instance()->print_one_line_solution_data(config, time, reducer.get_current_is_weight(), g.number_of_nodes(), g.number_of_edges() / 2,  solution_weight, time);
    }
    return 0;
}
