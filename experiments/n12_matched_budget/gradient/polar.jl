const LOWER = (0., -Float64(pi), -40.)
const UPPER = (32., Float64(pi), 45.)

function to_polar(physical)
    x, y, d = eachcol(physical)
    hcat(hypot.(x,y), atan.(y,x), d)
end

function to_physical(polar)
    a, phase, d = eachcol(polar)
    hcat(a .* cos.(phase), a .* sin.(phase), d)
end

function polar_gradient(polar, physical_gradient)
    a, phase, _ = eachcol(polar)
    gx, gy, gd = eachcol(physical_gradient)
    s, c = sin.(phase), cos.(phase)
    hcat(c .* gx + s .* gy, a .* (c .* gy - s .* gx), gd)
end

# Endpoints are excluded from the optimizer coordinates, and copied physically.
function assemble(free, start_polar, start_physical)
    polar = copy(start_polar)
    polar[2:end-1,:] .= reshape(free, size(polar,1)-2, 3)
    physical = (polar == start_polar) ? copy(start_physical) : to_physical(polar)
    physical[1,:] .= start_physical[1,:]
    physical[end,:] .= start_physical[end,:]
    polar, physical
end

function optimize_bounds(n_interior)
    lower = repeat(collect(LOWER); inner=n_interior)
    upper = repeat(collect(UPPER); inner=n_interior)
    vcat(reshape(fill(2.,3n_interior),1,:), reshape(lower,1,:), reshape(upper,1,:))
end
