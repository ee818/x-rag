# -*- coding: utf-8 -*-
"""知识图谱构建与查询定义。

领域：智能设备运维（承接实验二的知识表示成果），规模约 70 实体 / 150 三元组，
支持 2~4 跳的多跳推理查询。所有数据在代码中显式给出，便于复现与审计。
"""

from collections import defaultdict

# ---------------------------------------------------------------- 实体定义
# id: (名称, 类型, 一句话说明)
ENTITIES = {
    # ---- 设备
    "dev_terminal": ("智能巡检终端", "设备", "手持式巡检采集终端"),
    "dev_gateway": ("工业网关", "设备", "车间数据汇聚与协议转换设备"),
    "dev_edge": ("边缘服务器", "设备", "部署在机房的本地产推理节点"),
    "dev_meter": ("智能电表", "设备", "户外计量终端"),
    "dev_ap": ("无线接入点", "设备", "车间无线覆盖设备"),
    "dev_camera": ("智能摄像头", "设备", "视频巡检与识别终端"),
    "dev_robot": ("巡检机器人", "设备", "轨道式自动巡检平台"),

    # ---- 部件
    "part_battery": ("锂电池组", "部件", "设备主供电电池"),
    "part_charger": ("充电接口", "部件", "充电触点与协议电路"),
    "part_fan": ("散热风扇", "部件", "主动散热单元"),
    "part_heatsink": ("散热模组", "部件", "被动散热与导热结构"),
    "part_mainboard": ("主板", "部件", "设备核心控制板"),
    "part_power": ("电源模块", "部件", "AC/DC 供电单元"),
    "part_sensor": ("温湿度传感器", "部件", "环境与设备状态采集"),
    "part_storage": ("存储芯片", "部件", "本地数据存储介质"),
    "part_firmware": ("固件", "部件", "设备底层控制程序"),
    "part_comm": ("通信模组", "部件", "4G/以太网通信单元"),

    # ---- 症状
    "sym_hot": ("设备高温", "症状", "外壳或核心温度超过阈值"),
    "sym_bulge": ("电池鼓包", "症状", "电池外观膨胀变形"),
    "sym_nocharge": ("无法充电", "症状", "接入电源后电量不增加"),
    "sym_slowcharge": ("充电缓慢", "症状", "充电功率明显低于额定值"),
    "sym_fanstop": ("风扇停转", "症状", "风扇转速为零或卡滞"),
    "sym_alert": ("过热告警", "症状", "平台收到温度告警"),
    "sym_reboot": ("频繁重启", "症状", "设备无规律重启"),
    "sym_offline": ("通信中断", "症状", "设备心跳丢失"),
    "sym_dataloss": ("数据丢失", "症状", "采集数据缺段或损坏"),
    "sym_flicker": ("屏幕闪烁", "症状", "显示单元异常闪烁"),
    "sym_noise": ("运行异响", "症状", "设备内部出现摩擦噪声"),
    "sym_powerfail": ("无法开机", "症状", "按下电源键无响应"),

    # ---- 原因
    "cause_overcharge": ("过充", "原因", "长时间高压充电"),
    "cause_poorcool": ("散热不良", "原因", "风道受阻或导热失效"),
    "cause_dust": ("灰尘堆积", "原因", "进风口与散热片积尘"),
    "cause_bearing": ("风扇轴承磨损", "原因", "轴承润滑失效、阻力增大"),
    "cause_voltage": ("电压不稳", "原因", "供电波动超出容差"),
    "cause_firmware": ("固件缺陷", "原因", "固件版本存在已知缺陷"),
    "cause_electrolyte": ("电解液老化", "原因", "电池循环寿命衰减"),
    "cause_contact": ("接口接触不良", "原因", "触点氧化或松动"),
    "cause_memleak": ("内存泄漏", "原因", "进程内存持续增长"),
    "cause_emi": ("电磁干扰", "原因", "强电设备引入干扰"),
    "cause_high_temp_env": ("高温环境", "原因", "环境温度超出设计范围"),
    "cause_power_aging": ("电源模块老化", "原因", "电容衰减、输出不稳"),

    # ---- 措施
    "fix_replace_battery": ("更换电池组", "措施", "整体替换电池并做容量校准"),
    "fix_clean_duct": ("清理风道", "措施", "吹扫风道与散热片"),
    "fix_replace_fan": ("更换散热风扇", "措施", "替换风扇并做转速自检"),
    "fix_upgrade_fw": ("升级固件", "措施", "刷新到修复版本"),
    "fix_stabilizer": ("加装稳压器", "措施", "前端增加稳压与滤波"),
    "fix_tighten": ("紧固接口", "措施", "清洁触点并重新压紧"),
    "fix_replace_power": ("更换电源模块", "措施", "替换老化电源单元"),
    "fix_shield": ("隔离干扰源", "措施", "加屏蔽与走线整改"),
    "fix_replace_sensor": ("更换传感器", "措施", "标定并替换传感单元"),
    "fix_reseat_storage": ("重插存储芯片", "措施", "补焊/重插并做坏块检测"),
    "fix_paste": ("重涂导热硅脂", "措施", "清理旧硅脂后重新涂覆"),
    "fix_aircon": ("加装机房空调", "措施", "改善机房整体散热能力"),

    # ---- 备件
    "sp_battery": ("电池组备件", "备件", "仓库常备电池组件"),
    "sp_fan": ("风扇组件", "备件", "含支架的风扇总成"),
    "sp_power": ("电源模块备件", "备件", "同型号电源单元"),
    "sp_sensor": ("传感器备件", "备件", "校准后的传感单元"),
    "sp_storage": ("存储芯片备件", "备件", "同规格闪存颗粒"),
    "sp_paste": ("导热硅脂", "备件", "高导热系数硅脂"),

    # ---- 角色 / 系统
    "role_engineer": ("运维工程师", "角色", "现场处置责任人"),
    "role_remote": ("远程监控平台", "系统", "集中监控与远程运维"),
    "role_warehouse": ("备件库", "系统", "备件库存管理"),
    "role_ticket": ("维修工单系统", "系统", "工单派发与归档"),

    # ---- 环境
    "env_room": ("机房A", "环境", "恒温机房"),
    "env_workshop": ("生产车间", "环境", "粉尘与振动较大"),
    "env_outdoor": ("户外机柜", "环境", "日晒与温差显著"),

    # ---- 文档 / 工单 / 厂商（知识图谱中的"噪声实体"，只有入边没有出边）
    "doc_fan": ("风扇维护手册", "文档", "风扇更换与保养规程"),
    "doc_battery": ("电池规格书", "文档", "电池充放电参数说明"),
    "doc_sop": ("现场处置SOP", "文档", "标准处置流程"),
    "doc_fw": ("固件发布说明", "文档", "版本修复记录"),
    "doc_thermal": ("散热设计白皮书", "文档", "风道与导热设计要点"),
    "doc_power": ("电源选型指南", "文档", "电源容量与纹波要求"),
    "doc_net": ("通信调试手册", "文档", "链路与干扰排查步骤"),
    "doc_storage": ("存储可靠性报告", "文档", "闪存寿命测试数据"),
    "doc_sensor": ("传感器标定规范", "文档", "标定周期与方法"),
    "doc_warranty": ("质保条款", "文档", "备件更换与保修范围"),

    "tk_heat": ("高温工单集群", "工单", "同一批次的高温告警工单"),
    "tk_battery": ("电池召回工单", "工单", "电池批次召回记录"),
    "tk_offline": ("批量离线工单", "工单", "区域断网导致的离线工单"),
    "tk_reboot": ("重启问题工单", "工单", "重启问题的排查记录"),
    "tk_dataloss": ("数据丢失案例", "工单", "数据缺段的历史案例"),
    "tk_power": ("电源故障工单", "工单", "电源模块更换记录"),

    "ven_a": ("厂商A", "厂商", "电池与电源供应商"),
    "ven_b": ("厂商B", "厂商", "散热组件供应商"),
    "ven_c": ("厂商C", "厂商", "通信模组供应商"),
}

# ---------------------------------------------------------------- 关系定义
RELATIONS = {
    "hasPart": ("包含部件", "设备 → 部件"),
    "shows": ("出现症状", "设备/部件 → 症状"),
    "causedBy": ("由…引起", "症状 → 原因"),
    "fixedBy": ("处置措施", "原因 → 措施"),
    "needsPart": ("需要备件", "措施 → 备件"),
    "executedBy": ("执行角色", "措施 → 角色"),
    "occursIn": ("部署环境", "设备 → 环境"),
    "monitoredBy": ("被监控", "设备 → 系统"),
    "stores": ("存放于", "备件 → 系统"),
    "similarTo": ("相似于", "同类型实体之间的相似关系"),
    "handledIn": ("归档于", "措施 → 系统"),
    "deploys": ("部署", "环境 → 设备"),
    "hasDoc": ("相关文档", "实体 → 文档"),
    "hasTicket": ("关联工单", "设备 → 工单"),
    "madeBy": ("供应商", "部件/备件 → 厂商"),
}

# 反向关系：知识图谱为便于双向可达，构建时自动补充逆向边
INVERSE = {
    "hasPart": "partOf",
    "shows": "symptomOf",
    "causedBy": "causes",
    "fixedBy": "fixes",
    "needsPart": "usedBy",
    "executedBy": "executes",
    "stores": "stocks",
    "monitoredBy": "monitors",
    "handledIn": "contains",
    "occursIn": "hosts",
    "deploys": "deployedOn",
    "similarTo": "similarTo",
}

# 噪声关系不生成逆向边：文档/工单/厂商只作为"死胡同"分散搜索注意力
NO_INVERSE = {"hasDoc", "hasTicket", "madeBy"}
RELATIONS.update({
    "partOf": ("属于部件", "部件 → 设备"),
    "symptomOf": ("症状属于", "症状 → 设备/部件"),
    "causes": ("导致", "原因 → 症状"),
    "fixes": ("修复", "措施 → 原因"),
    "usedBy": ("被使用", "备件 → 措施"),
    "executes": ("执行者负责", "角色 → 措施"),
    "stocks": ("库存含", "系统 → 备件"),
    "monitors": ("监控", "系统 → 设备"),
    "contains": ("收录", "系统 → 措施"),
    "hosts": ("部署于", "环境 → 设备"),
    "deployedOn": ("部署位置", "设备 → 环境"),
})

# ---------------------------------------------------------------- 三元组
TRIPLES = [
    # 设备 - 部件
    ("dev_terminal", "hasPart", "part_battery"),
    ("dev_terminal", "hasPart", "part_charger"),
    ("dev_terminal", "hasPart", "part_fan"),
    ("dev_terminal", "hasPart", "part_mainboard"),
    ("dev_terminal", "hasPart", "part_sensor"),
    ("dev_terminal", "hasPart", "part_firmware"),
    ("dev_terminal", "hasPart", "part_comm"),
    ("dev_terminal", "hasPart", "part_storage"),
    ("dev_gateway", "hasPart", "part_power"),
    ("dev_gateway", "hasPart", "part_comm"),
    ("dev_gateway", "hasPart", "part_firmware"),
    ("dev_gateway", "hasPart", "part_mainboard"),
    ("dev_edge", "hasPart", "part_fan"),
    ("dev_edge", "hasPart", "part_power"),
    ("dev_edge", "hasPart", "part_mainboard"),
    ("dev_edge", "hasPart", "part_storage"),
    ("dev_edge", "hasPart", "part_heatsink"),
    ("dev_meter", "hasPart", "part_battery"),
    ("dev_meter", "hasPart", "part_sensor"),
    ("dev_meter", "hasPart", "part_comm"),
    ("dev_ap", "hasPart", "part_power"),
    ("dev_ap", "hasPart", "part_comm"),
    ("dev_ap", "hasPart", "part_firmware"),
    ("dev_camera", "hasPart", "part_sensor"),
    ("dev_camera", "hasPart", "part_storage"),
    ("dev_camera", "hasPart", "part_firmware"),
    ("dev_camera", "hasPart", "part_comm"),
    ("dev_robot", "hasPart", "part_battery"),
    ("dev_robot", "hasPart", "part_fan"),
    ("dev_robot", "hasPart", "part_sensor"),
    ("dev_robot", "hasPart", "part_mainboard"),

    # 部件 - 症状
    ("part_battery", "shows", "sym_bulge"),
    ("part_battery", "shows", "sym_slowcharge"),
    ("part_battery", "shows", "sym_powerfail"),
    ("part_charger", "shows", "sym_nocharge"),
    ("part_charger", "shows", "sym_slowcharge"),
    ("part_fan", "shows", "sym_fanstop"),
    ("part_fan", "shows", "sym_noise"),
    ("part_fan", "shows", "sym_hot"),
    ("part_heatsink", "shows", "sym_alert"),
    ("part_heatsink", "shows", "sym_hot"),
    ("part_mainboard", "shows", "sym_reboot"),
    ("part_mainboard", "shows", "sym_flicker"),
    ("part_power", "shows", "sym_powerfail"),
    ("part_power", "shows", "sym_reboot"),
    ("part_sensor", "shows", "sym_dataloss"),
    ("part_storage", "shows", "sym_dataloss"),
    ("part_firmware", "shows", "sym_reboot"),
    ("part_firmware", "shows", "sym_offline"),
    ("part_comm", "shows", "sym_offline"),

    # 设备 - 症状（直接观测）
    ("dev_terminal", "shows", "sym_hot"),
    ("dev_terminal", "shows", "sym_nocharge"),
    ("dev_edge", "shows", "sym_alert"),
    ("dev_edge", "shows", "sym_hot"),
    ("dev_meter", "shows", "sym_bulge"),
    ("dev_robot", "shows", "sym_noise"),
    ("dev_camera", "shows", "sym_offline"),

    # 症状 - 原因
    ("sym_hot", "causedBy", "cause_poorcool"),
    ("sym_hot", "causedBy", "cause_dust"),
    ("sym_hot", "causedBy", "cause_high_temp_env"),
    ("sym_bulge", "causedBy", "cause_overcharge"),
    ("sym_bulge", "causedBy", "cause_electrolyte"),
    ("sym_nocharge", "causedBy", "cause_contact"),
    ("sym_nocharge", "causedBy", "cause_power_aging"),
    ("sym_slowcharge", "causedBy", "cause_contact"),
    ("sym_slowcharge", "causedBy", "cause_electrolyte"),
    ("sym_fanstop", "causedBy", "cause_bearing"),
    ("sym_fanstop", "causedBy", "cause_dust"),
    ("sym_alert", "causedBy", "cause_poorcool"),
    ("sym_alert", "causedBy", "cause_high_temp_env"),
    ("sym_reboot", "causedBy", "cause_memleak"),
    ("sym_reboot", "causedBy", "cause_firmware"),
    ("sym_reboot", "causedBy", "cause_voltage"),
    ("sym_offline", "causedBy", "cause_emi"),
    ("sym_offline", "causedBy", "cause_firmware"),
    ("sym_offline", "causedBy", "cause_contact"),
    ("sym_dataloss", "causedBy", "cause_memleak"),
    ("sym_dataloss", "causedBy", "cause_voltage"),
    ("sym_flicker", "causedBy", "cause_voltage"),
    ("sym_flicker", "causedBy", "cause_contact"),
    ("sym_noise", "causedBy", "cause_bearing"),
    ("sym_noise", "causedBy", "cause_dust"),
    ("sym_powerfail", "causedBy", "cause_power_aging"),
    ("sym_powerfail", "causedBy", "cause_overcharge"),

    # 原因 - 措施
    ("cause_overcharge", "fixedBy", "fix_replace_battery"),
    ("cause_overcharge", "fixedBy", "fix_upgrade_fw"),
    ("cause_poorcool", "fixedBy", "fix_clean_duct"),
    ("cause_poorcool", "fixedBy", "fix_paste"),
    ("cause_dust", "fixedBy", "fix_clean_duct"),
    ("cause_bearing", "fixedBy", "fix_replace_fan"),
    ("cause_voltage", "fixedBy", "fix_stabilizer"),
    ("cause_firmware", "fixedBy", "fix_upgrade_fw"),
    ("cause_electrolyte", "fixedBy", "fix_replace_battery"),
    ("cause_contact", "fixedBy", "fix_tighten"),
    ("cause_memleak", "fixedBy", "fix_upgrade_fw"),
    ("cause_emi", "fixedBy", "fix_shield"),
    ("cause_high_temp_env", "fixedBy", "fix_aircon"),
    ("cause_power_aging", "fixedBy", "fix_replace_power"),

    # 措施 - 备件
    ("fix_replace_battery", "needsPart", "sp_battery"),
    ("fix_replace_fan", "needsPart", "sp_fan"),
    ("fix_replace_power", "needsPart", "sp_power"),
    ("fix_replace_sensor", "needsPart", "sp_sensor"),
    ("fix_reseat_storage", "needsPart", "sp_storage"),
    ("fix_paste", "needsPart", "sp_paste"),
    ("fix_clean_duct", "needsPart", "sp_fan"),

    # 措施 - 角色 / 归档
    ("fix_replace_battery", "executedBy", "role_engineer"),
    ("fix_clean_duct", "executedBy", "role_engineer"),
    ("fix_replace_fan", "executedBy", "role_engineer"),
    ("fix_upgrade_fw", "executedBy", "role_remote"),
    ("fix_stabilizer", "executedBy", "role_engineer"),
    ("fix_tighten", "executedBy", "role_engineer"),
    ("fix_replace_power", "executedBy", "role_engineer"),
    ("fix_shield", "executedBy", "role_engineer"),
    ("fix_replace_sensor", "executedBy", "role_engineer"),
    ("fix_reseat_storage", "executedBy", "role_engineer"),
    ("fix_paste", "executedBy", "role_engineer"),
    ("fix_aircon", "executedBy", "role_engineer"),

    ("fix_replace_battery", "handledIn", "role_ticket"),
    ("fix_replace_fan", "handledIn", "role_ticket"),
    ("fix_replace_power", "handledIn", "role_ticket"),
    ("fix_upgrade_fw", "handledIn", "role_ticket"),

    # 设备 - 环境 / 监控
    ("dev_terminal", "occursIn", "env_workshop"),
    ("dev_gateway", "occursIn", "env_room"),
    ("dev_edge", "occursIn", "env_room"),
    ("dev_meter", "occursIn", "env_outdoor"),
    ("dev_ap", "occursIn", "env_workshop"),
    ("dev_robot", "occursIn", "env_outdoor"),
    ("dev_camera", "occursIn", "env_workshop"),

    ("dev_edge", "monitoredBy", "role_remote"),    ("dev_gateway", "monitoredBy", "role_remote"),
    ("dev_terminal", "monitoredBy", "role_remote"),
    ("dev_robot", "monitoredBy", "role_remote"),

    # 环境 - 设备部署
    ("env_room", "deploys", "dev_edge"),
    ("env_room", "deploys", "dev_gateway"),
    ("env_workshop", "deploys", "dev_terminal"),
    ("env_workshop", "deploys", "dev_ap"),
    ("env_workshop", "deploys", "dev_camera"),
    ("env_outdoor", "deploys", "dev_meter"),
    ("env_outdoor", "deploys", "dev_robot"),

    # 备件 - 库存
    ("sp_battery", "stores", "role_warehouse"),
    ("sp_fan", "stores", "role_warehouse"),
    ("sp_power", "stores", "role_warehouse"),
    ("sp_sensor", "stores", "role_warehouse"),
    ("sp_storage", "stores", "role_warehouse"),
    ("sp_paste", "stores", "role_warehouse"),

    # 相似关系（用于扩展与消歧）
    ("sym_hot", "similarTo", "sym_alert"),
    ("sym_alert", "similarTo", "sym_hot"),
    ("sym_nocharge", "similarTo", "sym_slowcharge"),
    ("sym_slowcharge", "similarTo", "sym_nocharge"),
    ("cause_dust", "similarTo", "cause_poorcool"),
    ("cause_poorcool", "similarTo", "cause_dust"),
    ("part_fan", "similarTo", "part_heatsink"),
    ("part_heatsink", "similarTo", "part_fan"),
    ("fix_clean_duct", "similarTo", "fix_replace_fan"),

    # 噪声边：文档 / 工单 / 厂商（只进不出，用来考验启发式剪枝）
    ("sym_hot", "hasDoc", "doc_thermal"),
    ("sym_hot", "hasDoc", "doc_sop"),
    ("sym_bulge", "hasDoc", "doc_battery"),
    ("sym_nocharge", "hasDoc", "doc_sop"),
    ("sym_fanstop", "hasDoc", "doc_fan"),
    ("sym_reboot", "hasDoc", "doc_fw"),
    ("sym_offline", "hasDoc", "doc_net"),
    ("sym_dataloss", "hasDoc", "doc_storage"),
    ("sym_alert", "hasDoc", "doc_thermal"),
    ("sym_flicker", "hasDoc", "doc_power"),
    ("part_sensor", "hasDoc", "doc_sensor"),
    ("fix_replace_fan", "hasDoc", "doc_fan"),
    ("fix_replace_battery", "hasDoc", "doc_warranty"),
    ("dev_edge", "hasTicket", "tk_heat"),
    ("dev_terminal", "hasTicket", "tk_battery"),
    ("dev_gateway", "hasTicket", "tk_offline"),
    ("dev_ap", "hasTicket", "tk_offline"),
    ("dev_robot", "hasTicket", "tk_reboot"),
    ("dev_meter", "hasTicket", "tk_power"),
    ("dev_camera", "hasTicket", "tk_dataloss"),
    ("part_battery", "madeBy", "ven_a"),
    ("part_power", "madeBy", "ven_a"),
    ("part_fan", "madeBy", "ven_b"),
    ("part_heatsink", "madeBy", "ven_b"),
    ("part_comm", "madeBy", "ven_c"),
    ("sp_battery", "madeBy", "ven_a"),
    ("sp_fan", "madeBy", "ven_b"),
    ("sp_power", "madeBy", "ven_a"),
    ("sp_sensor", "madeBy", "ven_c"),
]


class KnowledgeGraph:
    """轻量有向多重图。边权默认 1（一跳一个代价），支持按关系过滤。"""

    def __init__(self, entities=None, triples=None, build_inverse=True):
        self.entities = dict(entities or ENTITIES)
        base = list(triples or TRIPLES)
        derived = []
        if build_inverse:
            seen = set(base)
            for h, r, t in base:
                inv = INVERSE.get(r)
                if inv and r not in NO_INVERSE and (t, inv, h) not in seen:
                    derived.append((t, inv, h))
                    seen.add((t, inv, h))
        self.triples = base + derived
        self.base_triples = base
        self.derived_triples = derived
        self._out = defaultdict(list)   # (h) -> [(r, t)]
        self._in = defaultdict(list)    # (t) -> [(r, h)]
        for h, r, t in self.triples:
            self._assert_entity(h)
            self._assert_entity(t)
            self._out[h].append((r, t))
            self._in[t].append((r, h))
        self.max_degree = max(1, max(len(v) for v in self._out.values()))

    def _assert_entity(self, eid):
        if eid not in self.entities:
            raise KeyError("三元组中的实体未定义: %s" % eid)

    # -- 基本访问
    def name(self, eid):
        return self.entities[eid][0]

    def etype(self, eid):
        return self.entities[eid][1]

    def out_edges(self, eid):
        return list(self._out.get(eid, ()))

    def in_edges(self, eid):
        return list(self._in.get(eid, ()))

    def degree(self, eid):
        return len(self._out.get(eid, ())) + len(self._in.get(eid, ()))

    def rel_name(self, rel):
        return RELATIONS.get(rel, (rel, ""))[0]

    def ids_of_type(self, etype):
        return [k for k, v in self.entities.items() if v[1] == etype]

    def stats(self):
        types = defaultdict(int)
        rels = defaultdict(int)
        for _, et, _ in self.entities.values():
            types[et] += 1
        for _, r, _ in self.triples:
            rels[r] += 1
        return {
            "entities": len(self.entities),
            "types": dict(types),
            "relations": dict(rels),
            "triples": len(self.triples),
            "base_triples": len(self.base_triples),
            "derived_triples": len(self.derived_triples),
            "avg_degree": round(sum(self.degree(e) for e in self.entities) / len(self.entities), 2),
        }


# ---------------------------------------------------------------- 查询定义
class Query:
    """一条多跳推理查询。

    head          起点实体
    target_type   期望答案的实体类型
    allow_last    允许的末跳关系（为空表示不限）
    max_hops      最大跳数
    text          用户自然语言问句
    """

    def __init__(self, qid, text, head, target_type, allow_last=(), max_hops=4, pivot=None):
        self.qid = qid
        self.text = text
        self.head = head
        self.target_type = target_type
        self.allow_last = tuple(allow_last)
        self.max_hops = max_hops
        # 关键实体约束：路径必须经过该实体（例如问句中显式提到的症状）
        self.pivot = pivot

    def accepts(self, node, incoming_rel, depth):
        """判断某状态是否已满足查询目标（可作答）。"""
        if depth == 0:
            return False
        if incoming_rel is None:
            return False
        if self.allow_last and incoming_rel not in self.allow_last:
            return False
        return None  # 由调用方补充类型判断，见 is_goal

    def is_goal(self, kg, node, incoming_rel, depth):
        if depth == 0 or incoming_rel is None:
            return False
        if self.allow_last and incoming_rel not in self.allow_last:
            return False
        return kg.etype(node) == self.target_type

    def to_dict(self, kg):
        return {
            "qid": self.qid,
            "text": self.text,
            "head": self.head,
            "head_name": kg.name(self.head),
            "target_type": self.target_type,
            "allow_last": list(self.allow_last),
            "max_hops": self.max_hops,
            "pivot": self.pivot,
            "pivot_name": kg.name(self.pivot) if self.pivot else None,
        }


QUERIES = [
    Query("Q01", "智能巡检终端出现设备高温，可能是什么原因？", "dev_terminal", "原因", ("causedBy",), 3),
    Query("Q02", "智能巡检终端无法充电，应采取哪些处置措施？", "dev_terminal", "措施", ("fixedBy",), 4),
    Query("Q03", "设备高温通常由什么原因引起？", "sym_hot", "原因", ("causedBy",), 2),
    Query("Q04", "电池鼓包需要准备哪些备件？", "sym_bulge", "备件", ("needsPart",), 4),
    Query("Q05", "边缘服务器出现过热告警，根因是什么？", "dev_edge", "原因", ("causedBy",), 4),
    Query("Q06", "风扇停转应该怎么处置？", "sym_fanstop", "措施", ("fixedBy",), 3),
    Query("Q07", "工业网关通信中断，可能的原因有哪些？", "dev_gateway", "原因", ("causedBy",), 4),
    Query("Q08", "数据丢失的处置措施由谁执行？", "sym_dataloss", "角色", ("executedBy",), 5),
    Query("Q09", "智能电表电池鼓包，最终需要哪个备件？", "dev_meter", "备件", ("needsPart",), 5),
    Query("Q10", "设备高温的处置措施需要哪些备件？", "sym_hot", "备件", ("needsPart",), 5),
    Query("Q11", "巡检机器人运行异响，根因和措施是什么？", "dev_robot", "措施", ("fixedBy",), 4),
    Query("Q12", "频繁重启可能的原因是什么？", "sym_reboot", "原因", ("causedBy",), 2),
    Query("Q13", "机房A 中的边缘服务器温度告警，应该由谁处理？", "env_room", "角色", (), 5),
    Query("Q14", "充电缓慢的根因有哪些？", "sym_slowcharge", "原因", ("causedBy",), 2),
    Query("Q15", "屏幕闪烁应采取什么措施？", "sym_flicker", "措施", ("fixedBy",), 3),
    Query("Q16", "无法开机的设备需要更换什么备件？", "sym_powerfail", "备件", ("needsPart",), 5),
    Query("Q17", "生产车间的智能摄像头离线的处置路径是什么？", "dev_camera", "措施", ("fixedBy",), 4),
    Query("Q18", "风扇停转最终需要更换哪个备件？", "sym_fanstop", "备件", ("needsPart",), 5),
    Query("Q19", "过充这种原因，一般用什么措施处置？", "cause_overcharge", "措施", ("fixedBy",), 2),
    Query("Q20", "哪些处置措施会用到风扇组件这个备件？", "sp_fan", "措施", ("usedBy",), 4),
]


def build_kg():
    return KnowledgeGraph()


def build_queries():
    return list(QUERIES)


if __name__ == "__main__":
    kg = build_kg()
    import json
    print(json.dumps(kg.stats(), ensure_ascii=False, indent=2))
    for q in build_queries()[:3]:
        print(q.qid, q.text, kg.out_edges(q.head)[:3])
