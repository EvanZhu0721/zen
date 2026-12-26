#pragma once
namespace q6_layout {
static constexpr int layers[31]={0,1,2,3,4,5,6,7,8,9,10,11,12,13,15,16,17,19,20,21,22,23,24,25,27,28,31,32,33,34,37};
constexpr bool cached(int layer) {
    for(int id:layers) if(layer==id) return true;
    return false;
}
static constexpr char experts[]=R"(blk\.(0|1|2|3|4|5|6|7|8|9|10|11|12|13|15|16|17|19|20|21|22|23|24|25|27|28|31|32|33|34|37)\.ffn_.*_exps\.weight)";
}
