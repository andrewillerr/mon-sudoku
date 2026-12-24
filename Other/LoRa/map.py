import xml.etree.ElementTree as ET

def convert_osm_to_inet(osm_file, output_xml):
    tree = ET.parse(osm_file)
    root = tree.getroot()
    
    # เก็บพิกัด Node ทั้งหมด
    nodes = {}
    for node in root.findall('node'):
        nodes[node.attrib['id']] = (node.attrib['lon'], node.attrib['lat'])

    # สร้างโครงสร้าง XML ปลายทาง
    inet_env = ET.Element("config")
    
    # วนลูปหาอาคาร (Way ที่มีแท็ก building)
    obj_id = 0
    for way in root.findall('way'):
        is_building = False
        for tag in way.findall('tag'):
            if tag.attrib['k'] == 'building':
                is_building = True
                break
        
        if is_building:
            obj = ET.SubElement(inet_env, "object", id=str(obj_id), material="brick", fill_color="128 128 128", opacity="0.8")
            polygon = ET.SubElement(obj, "polygon")
            
            for nd in way.findall('nd'):
                node_id = nd.attrib['ref']
                if node_id in nodes:
                    lon, lat = nodes[node_id]
                    ET.SubElement(polygon, "point", x=lon, y=lat)
            obj_id += 1

    # บันทึกเป็นไฟล์ XML
    tree_out = ET.ElementTree(inet_env)
    tree_out.write(output_xml, encoding="utf-8", xml_declaration=True)
    print(f"Success! Converted {obj_id} buildings.")

# เรียกใช้งานฟังก์ชัน
convert_osm_to_inet('map.osm', 'obstacles.xml')