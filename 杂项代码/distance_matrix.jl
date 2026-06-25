# dis_m = ComplexF64[0+0im,0+3im,-4+0im]
# dis(n,m) = abs(dis_m[n] - dis_m[m]) 
# print(dis(1,3))

# A = [0 3 4;3 0 5;4 5 0]
# print(A[2,3])
Num_atoms = 4
function Create_dict(n)
    string1 = String[]
    string2 = Int[]
    for i in 0:2^n-1
        add = lpad(string(i, base=2), n, '0')
        string3 = replace(add, '0' => 'g', '1' => 'r')
        push!(string1, string3)
        push!(string2, i+1)
    end
    return Dict(zip(string1,string2))
end
d2 = Create_dict(Num_atoms)
for k in sort(collect(keys(d2)))
    println(k, " => ", d2[k])
end

