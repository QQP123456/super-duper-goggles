using NetworkLayout
using CairoMakie
using GraphMakie
using Graphs

adj = [
    0 0 0 1 1 0 ;
    0 0 0 0 1 0 ;
    0 0 0 0 0 1 ;
    1 0 0 0 0 1 ;
    1 1 0 0 0 1 ;
    0 0 1 1 1 0 
]

g = SimpleGraph(adj)
layout = Spring(seed = 4, pin=Dict(5=>(0.0,0.0)))

f,ax,p = graphplot(g, layout=layout)
ax.aspect = DataAspect();f

