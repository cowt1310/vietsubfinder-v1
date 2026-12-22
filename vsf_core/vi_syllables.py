"""
How common Vietnamese syllables are, to choose between spellings that look almost the same.

Derived from the Vietnamese word list of `wordfreq` by Robyn Speer (https://github.com/rspeer/wordfreq),
reduced to single syllables and rounded, and completed with rarer syllables counted in the Vietnamese
Wikipedia (Wiki40B, CC BY-SA 3.0). Spellings that Vietnamese does not allow are left out. The list is
available under the Creative Commons Attribution-ShareAlike 4.0 licence
(https://creativecommons.org/licenses/by-sa/4.0/); this file is too.

Each group holds the syllables whose frequency is 10 ** (-key / 10).
"""

_GROUPS = {
    18: """
        là và
    """,
    19: """
        có của
    """,
    20: """
        các một được
    """,
    21: """
        cho không trong
    """,
    22: """
        người này với đã ở
    """,
    23: """
        thể để
    """,
    24: """
        công họ khi làm như những ra sẽ tại từ về đến
    """,
    25: """
        bị chính chỉ cũng học lại ngày năm phải số sự thành tôi vào ông đó đầu động
    """,
    26: """
        bộ chúng còn gia mà mình nam nhà nhân nhưng rất sau thì thế thực trên việc đi điều
    """,
    27: """
        anh bạn con cả cần hiện hành hình hơn nhiều nhất nên nó nước phát quốc sinh sử theo thời tin
        trung vì đây đại
    """,
    28: """
        biết bản cao chủ cách cùng cầu do dân dụng hay hội khác kết lên lý nào nói nếu pháp qua quan
        ta thích thấy thị thứ trước trường tên tốt viên việt văn vị xuất đang định đồng độ
    """,
    29: """
        bình bảo bằng chức cuộc cơ cảm em giúp giải giới hai hoặc hợp liên lượng lớn mới ngoài nhận
        phần quá sản sống tháng thông thường trình tế tới tự vậy vụ yêu ý ăn điểm đường
    """,
    30: """
        ban bao bất bắt chi chiến chưa cái cô cấp giáo giờ gì gọi hoa hàng hóa hệ khu kinh kỳ loại
        lần lực minh muốn máy mặt mọi mỹ nay nghiệp nguyên nhau nhiên phòng phương rằng rồi tay tham
        thêm thống thủ thức tiếng tiếp tiền toàn trị trở tác tìm tích tính tạo tập tổ vẫn xe xem xã
        đặc địa đối ảnh
    """,
    31: """
        an bà bài bên bố bởi chuyển chú cá diện gian hiệu hoạt hãy hết luôn lúc lập lịch lời mẹ ngay
        nhanh năng nơi nữ phong phân phố quyền sao sách sĩ thiết thuật thuộc thật tiên trang triển
        truyền trí tâm tình tư tất tỉnh tổng tử vật vực điện đánh đông đơn đạo đất đề đều
    """,
    32: """
        ai ba bay biến biệt báo bỏ chiếc chuyện chơi chương chất chế chị cuối câu cảnh cổ cứu cửa
        diễn dài dùng dưới dịch dự giao giá giữa gần hiểu hà hòa hỏi khoa khoảng kế liệu lưu lấy
        mang mục nghĩa nghệ nguyễn nhiệm nhìn nhật nhỏ nội nữa phẩm phụ phục quân quả sáng sát sở
        thanh thay thi thiên thu thái thân thương thần tinh tiêu tiến tra tranh trưởng trọng tuy tài
        tăng tương từng viết vô vấn vệ vừa xác đoàn đình đúng đưa đặt đẹp đồ đổi đội đời đủ đức ấy
    """,
    33: """
        biển biểu bác bán bé bóng bệnh chung chí chắc chịu chọn chứng cung cố cộng cứ danh di dù
        dương dẫn dựng giả giống giữ gặp gồm hoàn hoàng huyện hướng hải hồ hữu in khí khó kiến kiểm
        kể màu mạnh mất mắt mở nghe nghĩ nguồn nhập nổi phía phủ quyết quản quận rõ rộng sơn thư
        triệu trả trẻ tuổi tưởng tối tục viện vui vùng vận xin xây yếu âm đêm đấu ứng
    """,
    34: """
        a bàn bắc ca chia chuẩn chân châu chúa chẳng chết chống cây cư du duy dạng dễ giám gái gây
        hôm hạ hạn hậu hồng hộ khiến khách kim kiếm kiện kích ký long luật lâu lãnh lòng lễ lệ mua
        mô môi mùa mạng mặc mỗi nghiên nghị ngoại nhiệt nhóm nhạc nằm phim phá phép phạm quy quý
        quảng sang sân sư sắc sức the thuốc thủy tiểu trái trò trần trận trời trợ trực tuyệt tuần ty
        tàu tây tượng uống vi vài vòng vũ xa xuống y án ít đa đau đoạn đàn đá đáng đâu đóng đô đôi
        đạt đảng độc
    """,
    35: """
        buổi cha chuyên chút chạy chỗ cánh cáo cập cực doanh dung dòng dục ghi giảm hoạch hàn hát
        hơi hưởng hồi i khai khá khả khẩu khỏi kỷ kỹ lan linh lo lạc lệnh lớp lợi may miền máu mã
        mật ngôi ngủ nhé nhớ nền phút phản quang quay riêng so thiếu thoại thúc thảo thắng tiết to
        trai tránh tuyến tuyển tân tướng tấn tịch tỷ vàng vẻ vọng vợ xử yên áo áp đào đảo đứng ấn ủy
    """,
    36: """
        biên bánh bí bước bảng bắn bổ chiều chấp chắn chứ chữ coi càng căn cười cải cấu cụ da dành
        dấu giai giang giác giết gửi hiểm huy hy hương hại hạnh hạt hắn hỗ khảo khỏe khởi kia kiểu
        kéo la lai luyện luận lá lâm lê lĩnh lương lẽ lỗi lộ mai mong món môn mấy mẫu mềm mức nghi
        nghiệm nghỉ ngon nguy ngành ngồi ngữ nha nhằm ninh niên nàng nông nạn phi phiên phó phú phổ
        quanh quần sai suy sông sẵn sớm thuận thánh thôi thú thơ thưởng thượng thấp thất thầy thử
        toán trúc trắng tòa tôn tố tốc tội tức vai vua xuân xảy đen đầy đọc đốc đừng ổn
    """,
    37: """
        binh băng bại bầu bức chiếm chiếu chuyến chồng chờ chứa cũ cạnh cầm cậu cắt cục cử dây dạy
        dữ gốc hiệp hãng hôn hạng hầu khóa khối kính kẻ lao lạ lửa lựa ma mãi mạch mại mối nga
        nghiêm ngài ngăn ngắn ngờ ngựa nhờ niệm nuôi núi nặng nối phúc phận phối quen quán rượu song
        suốt sâu súng sơ sắp sợ tai thao thuyết thậm thẳng thừa tim trao trách trì trương trạng
        tuyên tái tín tộc ví vương vượt vốn vời xong xung xuyên xếp á âu đem đài đăng đảm đỏ đổ ơn
        ước
    """,
    38: """
        buồn buộc bào bây bữa chim chu chàng chào cháu chúc chăm chữa cuốn cà cưới cường cận cứng
        diệt dõi dần dụ dựa e giản giấy góp gắng hàm hùng hưng hẳn hề họa hủy kháng khúc khăn khắc
        kê liệt loài loạn ly làng lái lão lính lược lạnh lắm lắng lục miệng mái mùi mơ mời mừng ngân
        ngôn ngươi ngọc nhiêu nhiễm nhắc nóng phê phí phóng phù phường phật quên ràng rút rơi rời
        rừng sa siêu soát suất sàng sóc sóng sạch sứ sửa thiện thiệu thoát thí thôn thận thịt thụ
        truy truyện trùng trưng trụ trừ tu tóc tông túi tĩnh tường tạm tạp tả tải tấm tầm tầng tận
        tỏ tồn u võ vĩnh vườn vết xanh xét xúc xương xấu xứ ánh ích ô điển đoán đám đích đương đạn
        đấy đột đỡ đứa ương
    """,
    39: """
        bang bom bày bãi bạc bạch bậc bọn bốn bụng chó chóng chùa chảy chậm chặt chỉnh chụp cát cơn
        dầu dừng già giáp hoá hài hào hút hảo hẹn hồn hộp khánh khắp khủng ko kì liền loạt lành lông
        lượt lối màn mắc mộ mực nguyện ngàn ngũ ngược ngừng no nâng não nắm nổ nỗi nợ nửa quà rối
        sung săn sắt sổ tam thang thuê thác thăm thước thập thọ thỏa thổ thờ thở tiện triều trại
        trải tá tù tắc tắm tắt tặng tờ uy vinh vân xinh đà đèn đón đẩy đậu đỉnh đợi ẩm ẩn
    """,
    40: """
        bi bá bè bò bật bề bồ bờ cam can che cháy chạm chặn cân cương cấm cẩn cặp cổng cờ dao dàng
        dám dưỡng dạ dậy dị dọa ga ghế giành giây gió giường giảng giấc giọng giỏi gà gắn gỗ ha
        hoang huynh huyền huấn hè hấp họp hỏa hỏng hổ hứa hứng khiển kho khoản khám khô khổ kênh kêu
        kịch lí lưng lầm lẫn lỗ lộc miễn mày mê mông mũi mưa mười mạc mắn mệnh mệt ngang nghề ngô
        nhẹ niềm nỗ on phan phiếu phái phạt phức quê quỹ sài sáu sạn tan thiệt thoải thua thuyền thù
        thăng thạch thẩm tri trào trông trấn trồng trục trữ tung tàn tán tô tùy tần tệ tỉ tổn viễn
        vĩ vẽ vỡ xâm ác đo đuổi đáp đẳng đế đệ địch đỗ ưu ả ống ủng
    """,
    41: """
        biện buôn bám bão bơi bạo bảy bối canh chuỗi chuột chánh chấm chối chợ chừng cup căng cản cỏ
        cốt cựu dinh dày dính dĩ dũng dư dặm giàu giày gòn góc gấp hiến hiển hoài hô hư khuyên khán
        khóc khấu kém kịp lam lang loan lui lãng lôi lăng lưới lặng mi mãn mảnh mẽ ngã ngọt ngực nhu
        nhánh nhảy nhắn ném o pha phu phán phước phỏng rác rãi răng rửa tha thai thuế tháo tháp thả
        thảm thằng thẻ thịnh tiếc tiệc top treo trà trích tròn trú trăm trốn trống trứng tách túc
        tảng tọa tống tụ tứ ung vong vạn vỏ xu xưa xứng ép úc đai đe đinh điệp điệu đua đuôi đòi đĩa
        đập đền đốt đồn đựng ạ ảo ấm ốc
    """,
    42: """
        bia bách bát bẩn bận bến bếp bột cai chai chinh chiêu chán chín chăn chấn chở chủng co cán
        cãi côn cú cướp cảng cất cẩm cốc cột cỡ cụm de duyệt dàn dã dường dược dọc dứt gan giam giãn
        giận gương hang hi hiếm hiếu ho hoan hoà hung huyết huế hán hòn hầm hằng hối hỗn khuyến
        khuôn khái khẳng khổng kiên kèm kín kệ liều luân lào lát lô lũ lừa man mau me miếng my mát
        mèo móc mưu mạn mồi mộc nghèo ngón ngơi ngạc ngại ngọn nhi nho nhẫn non nô nấu phiền pháo
        phẫu quyển rau rắn san say soạn sánh sót sẻ sữa sỹ than thiền thiểu thuần thách thám thùng
        thải thợ tia tiêm trinh trúng trăng trưa trạm trầm trộm tuyết tuấn tàng tùng tú tước tựa van
        viêm vé xóa xưởng ái ám ân ôm úy đan đeo điền đàm đợt ức
    """,
    43: """
        by bông bùi bút bỉ bồi bụi chép chìm chư chả cám cống cửu duyên dáng dâm dạo dọn ghé gián
        giáng giấu gói heo hiền hoảng hôi hẹp it kem khen khoan khoáng khung khuẩn khát khích khôi
        khôn khẩn khứ kiều kiệt kí kĩ kỉ leo lân lãm lò lưỡi lầu lắp lẻ lọc lỏng lồ lồng men muối
        muộn màng mây mì mù mạo mến mọc mỏi mồ mộng na nguyệt ngầm ngắm nhuận nhãn nhượng nhấn nhị
        nét nút nướng nạp nấm nẵng phe quái quỷ rồng su sàn sưu sốt sợi tang tao thép thưa thạnh
        thụy tiềm triết trôi trượt trịnh tuân tám táo tóm túy tươi tạ tốn tủ vang ven vuông vây vú
        vội vững xoay xá xích xóm xô xạ à ôn đoạt đói đầm đằng đặng đồi ơi ấp ổ
    """,
    44: """
        am buông bàng bái béo bê bấy bền bọc bỏng bốc bội bớt chuông chôn chăng cong cáp cúc cược
        cắm củng cự diệp diệu dâng dâu dãy dò dịp gai ghép ghét giật gánh gã gạo gối gỡ gợi hot hoại
        huệ huống huỳnh hâm hãi hưu hận im khang khoá khoác khoẻ khói kiếp li lùi lùng lúa lưỡng lặp
        lệch lộn lỡ lợn má mét móng măng mũ mươi mượn mảng mỏ nai nghìn ngoan ngư ngưỡng ngập ngộ
        ngự nhạt nhầm nhắm nhịp nát nâu nương nạ nề nộp nụ ong phấn phẳng phế quyến quát quét quỳ
        quỳnh ruột rũ rẻ rốt suối sụp thiệp thoái thuẫn thắc thỉnh thổi ti tiệm tre tràn trân trật
        trộn tạng tật tớ uỷ va váy vả vịnh xi xăng óc điên đáo đáy đâm đùa đạp đậm đắc đẻ đống đớn
        ưa ồn
    """,
    45: """
        be bích bó bóp bù bùng bưu bắp bể bọ bồn chiêm chiết chua chuyền chén chìa chẩn chẽ chốt
        chục cuồng cuộn cài cóc cơm cưỡng cạn cậy cắn cắp cừu dong dải dắt dẹp dốc dối eo giặt go gõ
        gấu gọn hân hắc khoang khoảnh khuyết khỉ khớp kỵ lau liêu liễu làn lót lõi lũy lườn lạm lạp
        lạt lật lọt manh mâu mò mòn múa mầm mậu mỏng mốc mổ mờ mỡ nghiện nghịch ngoái ngu ngào ngưng
        ngợi nhàng nhĩ nhơn nhện nhỉ nhục nhựa ni nêu nôn nắng nốt nồng nở phun phùng phượng phổi
        phụng pin quạt quế ranh ray ruộng rào rắc rộn sam sáp sói sướng sườn sốc thoảng thuỷ thâm
        thèm thô thơm thắt thỏ tom toà triệt tràng tráng trâu trạch trừng tuệ tào tê tím tò tản tảo
        tỏa up voi vu vành vượng vải vắng vịt vở xà xám xí xông xưng yến đoan đòn đúc đạc đắn đếm
        đới đụng đứt ướt
    """,
    46: """
        at buồng báu bã bấm bệ bổng chuồn chà châm chém chọc chớ cu cua cúi cúng cúp cởi củ day don
        dại dập dỗ dội dời dở gay gác gãy gò gạch gạt gốm gởi ham hong hoành hoãn hoạn hít hò hạch
        hạm hả họng hố hở khe khiêm khiêu khiết khoai khoái khoán khê khía khơi khải king kiêm kiêu
        kiệm kép kẹo kẹt le liêm lây lùn lăn lũng lường lạng lắc lặn lọ lột lữ miêu muôn muội mường
        mẫn mặn nghiêng ngãi ngẫu ngắt ngột ngụ ngục ngừa nhan nhiếp nhã nhì nhũng nhạy nhặt nhọn
        nuốt nén nón nảy nọ phiêu quãng ro run rung râu rạp rập rẽ rễ rỉ rủi sen si son sâm sét sôi
        súc sút sương sẹo sờ that thiếp thung thói thùy thạc thầm thục thự tiễn trùm trắc trễ tui
        tát tí tôm tơ tẩy tết tể tị tịnh tụng tựu uyên vay ván vâng vũng vạch vất vặt vẹn xen xoắn
        xì xăm xế điêu đãi đè đê đính đôn đắm đắp đắt đệm ốm
    """,
    47: """
        ao banh ben bo bong buýt bèn bì bìa bùn búp bơ bơm bạt bộc bực chay chiên chèo chéo chì chùm
        chướng chốn chớp cành cõi cưng cưỡi cấy cẩu cối cồn cỗ cớ dán dê dặn dệt dịu dỡ gen ghen
        giặc giọt gũi gậy hiếp hái hãm hước khan khanh khao khinh khiếp khiếu khuất khâu khéo khử ki
        kiềm kong két kông kẹp lung luồng láng lánh lạy lấn lấp lụa lứa miên miện mu mãnh mĩ mập
        ngai ngây ngất ngậm ngụy nhai nhiễu nhường nhược nhở not nàn pa phiến phím phô quyên quí
        quầy rách rèn rạch rải rể rỗng sun sắm sếp thiêng thoả thúy trọn trội tà tăm tặc tồi viếng
        vuốt vách vươn vỗ vợt xài xách xả xỉ ê êm út đam đuối đàng đấng độn ư ớt ủi
    """,
    48: """
        bính bóc bôi bướm bầy bẩm bẫy bẻ bế bỗng cay chan chanh chen chip chui chuối chuồng chuộng
        chằm chặng chửi cò còi cù cạo cặn dai dan diệm dì dơi dưa dồn dừa eu ghê giơ giếng gân gầm
        gục han hao he huân hèn hét hông hạo hẻm hụt khoe khuynh khuê khương khốn khống kon kẽ kề
        len loa lãi lén lơ lướt lười lượn lận lậu lề lội lụt lựu mao miếu mác mẻ nang nghiền nghiệt
        ngâm ngõ ngạch ngạo ngốc nhung nhuộm nhát nháy nhí nhôm nhũ nhấc nhốt nhồi nhổ niêm nung náo
        nôm nắp nếm nến nếp nồi nứt oanh phanh pho phác phơi quách quấy ri rong ruồi rã rùa rạn rảnh
        rổ rỗi rớt rụng rực sanh set soi soo são sê sùng sảnh sấu sập sỉ sọ sừng thiêu thoáng thê
        thính thấm thấu thầu thắn thề thối thủng toa tro trán trêu trù trơn tuyền táng túng tý tạc
        tấu tụi uyển uốn viền vác vòi vòm vôi vứt xoa xuôi xé xót xôi xướng yết yểm ào ôi đao đun
        đành đái đèo đùi đũa đạm đậy đố đốm đực ướp ấu
    """,
    49: """
        ac bén búa bịt bọt bổn chang choáng chuộc chày chè chênh chích chùi chước chưởng chải chật
        chọi chợt cia cuống cày côi căm cưa cọ cụt cừ diên dưng dận dẻo gi giã gìn găng gầy gắt gừng
        hoạ huỷ hãn hăng hệt hổng ian ken keo kha khuya khép khốc kèo kìm kẽm lanh liêng luyến lách
        lư lầy lẫy lều lộng lờ mac min moi mào mép mìn mắm mịn mồm mụ nan neo nghênh ngà ngó ngưu
        ngần ngặt ngứa nhái nhúng nà né nóc nại nản nộ oai phàm phàn phì phôi po pop que roi ron ru
        ryan rán ráp rãnh rót rô rước rệt rịa rỡ se seo sáo séc sô súp sưởi sọc tem tho thuở thà
        thảy thới trói trướng trượng trọ tum tề tệp tủy un ve vã vãn vướng vần vặn vớt vụn xoáy xê
        xít xíu xơ xảo xịt điếu điềm đãng đấm đục ơ ưng ồ
    """,
    50: """
        bit but buồm bành bít bón bú băn bạ bả bồng bới bừa chao chê chói chót chảo chốc chồn chổi
        càn cào cúm cước cọc củi dang diêm diễm diễu duệ dật dồi dứa en ep get gieo gioan giun giêng
        giầy giềng gom gu guy gào gáy góa gươm gặt hat hiên hoán hoả hoắc hoằng há háo hãnh hươu hạc
        hốt hột hức ip khoăn khuếch khâm kèn kíp lay leon liếm lon lu léo lằn lốc lốp lồi lở lừng
        miến muỗi mài mách mía mùng mạ mạt mắng mỉm nguyền nguội ngòi ngói ngạt ngẩn ngọ nham nhàm
        nhàn nhào nhá nhâm nhét nhóc nhô nhăn nhưỡng nhậm nhậu nhịn nhủ nhức nã nãy nè nòng nấy oan
        oán phao phách phò phả quạ quấn quất quật ram rang rét rên rêu rò rưỡi rạng rậm rủ siết suýt
        sào sòng sưng sầm sầu sỏi sụt sủa sủng ten then thoa thoi thuyên thét thạo thản thắp thẳm
        thềm tiễu trá trác trâm trút trặc tua tuất tuỳ té tưới tấp tẩm tẩu tẻ tỉa tụt tỳ tỵ von vò
        vóc vùi văng vảy vấp vẫy vắc vớ vờ xay xấp xắn úp đu đày đán đả đẫm đắng đẽ đọng đốn ất ầm
        ếch ừ
    """,
    51: """
        ang au bin biếng bon bu báng bênh bùa bưởi bầm bậy bửu ceo choi choàng chài cháo chèn chòm
        chưng chạp chậu chổ cáu câm cốp diều doc doãn dào dơ dậu dột gang giàn giê giỏ giục gán gót
        gật hit hoi hé hòm hợi hủ kai kang khiên khiếm khoát khỏa kiêng kè kình kị lim liu luộc lã
        lìa lít lóc lõm lăm lẽo lửng main mo moon mão mút mấu mẩu mẹo mọt mớ mỳ ngao ngoạn ngơ ngạn
        ngải ngủi ngửa ngửi nhẵn nhọc năn nể nỉ phẫn phồn phồng qui quẩn quỵ re reo rà rành rìa ròng
        rơm soái suôn sạc sấm sẫm sồi sửu te thiến thuột thâu thìn thẹn thệ tiếu tiệt toan trãi trèo
        trăn trọt trỗi trứ tuột tã tía tưng tầu tỏi tụy uất vá vét võng vạt vầy vắt vọt vụng vựng vỹ
        xao xoài xoá xua xui xáo xước xẻ xỉn xịn xộn điếm điểu đút đặn địt ố ủ
    """,
    52: """
        bai bói bô bún băm bướu bần bẩy bỉnh bịa bịch bộn bừng cang cat cau chun chàm chóc chóp chầu
        cút cạp cằm cằn cọp cổn den die diêu doi doạ duyện dãi dùm dĩa dạt dấy dẫu dằn dẻ dốt et gam
        gao giò giòn got gả gập gặm gộp gớm hanh hen him hon hop hun huyên huyệt hí hót húc hốc hỡi
        hựu hỷ ke khuấy khăng khảm khế kiệu ku kén kìa kạn kẻo kền let loãng loét lì lùa lẩn lặc lẹ
        lợp lụy lỵ map mon máng mâm mân mít múi mễ mốt mồng mứt nanh net nghẹt nghẽn ngoãn ngoặt
        ngáy ngượng ngả ngẩng ngẫm ngỗng nhuyễn nhích nhả nhấm nhấp nhằn nhẹn nhộn nhớt niệu nom náu
        núm nơ nạt nặc nọc nới nực oa pan phiện phà phất phỉ phộng phớt quăng quậy quặng ran rao rap
        ren ráng ráo rèm rình rùng rầy rẩy rộ rợn sim sum sành sán sò sưởng sảng sục thiêm thiều
        thon thoạt thêu thình thóc thằn thớt thừng tiệp toi toạ tru trát tròng trĩ trơ trầy trẫm trệ
        trọc trỏ tuý tít tòng tơi tạt tằm tốp uông uẩn vo vung vy vãi vẩn vằn vẹt vệt xiêm xuồng xào
        xát xỉu xổ ya át điếc đò đùng đúp đản đổng ải ập ối ổng ỷ
    """,
    53: """
        bot bịp bời chiểu chôm chần chập chắt chồi chừ chừa com còng cùi cỏi cộ diệc dè dép dí dượng
        dấn dầm dẫm dữu dực ganh gièm giông giùm giấm giở giỡn gàng gạc gội hinh hu hê hòng hóc hùm
        hú húng hăm hắt hằn hỉ hời hử ia ka khét khóe khất khố kit kun ky lem lin luồn láo lép líu
        lóng lún lúng lút lượm lẳng lẻo lỏi miệt mãng mè méo mương mướn mượt mận mị mọng mụn mủ
        ngách ngán ngóng ngõa ngầu ngỏ ngụm nhe nhoáng nhám nhõm nhút nhạo nhỡ noi nong noãn nu nách
        nêm nín nít nôi núp nấc nấp nậm nệm nịnh pat phai phèn phình phích phông pi quai quáng quẻ
        rom râm rê rìu răn rẫy rọi rốn rồ rợ rủa sin sing sám sấy sắn sộ teo thong thuỵ thây thò
        thỏi thốn thốt tien tong toái toại toả toản true tràm trảng trầu trừu tuế tuồng tày tánh tâu
        tì túm tột tủa tửu uế vip vít vơ vẩy vế vữa xiên xiếc xo xù xẩy xẻo xỏ xốp yang yếm ách áng
        ó đít ắt ỏi
    """,
    54: """
        ap boong bung bàu bân bôn bướng bẹp bốt bở bợ bục bự cap ce chat chiêng choán chét chíp chơn
        chận chắp chằng chẵn chệch chỏm cuốc cõng cún cồng cội cợt dom dùi dĩnh dỏm eun ghim ghẻ gio
        giăng giũ giương giằng giễu giỗ giời gun gài gãi gấm gỉ hye hách héo hũ hặc hẻo hới hừ ic
        kan kham khay kheo khoanh khong khuỷu khùng khước khắt khẽ khờ kiền liếc lot lác lình lươn
        lạch lả lẩm lố mia mui mun muỗng mó mõm mề mền mỉ mỉa mửa nao nat nem ngan nghẹn nguyen ngóc
        ngấm ngớ ngỡ ngợm ngừ nhoi nhuệ nháp nhúc nhún nhơ nhạn nhảm nhầy nhọ nhờn nhừ nài nành nê
        níu nòi nạc oi om pay pen phiếm phạn phết phở pu pô qu quyện quàng quýt quỉ rai rain rich
        rim riềng room rát rè rít rùi răm rượt rận rặng soon sá sên sả sải sảy sẳn sặc sệt sỡ sụn
        tanh them thing thiếc thuy thán thìa thím thắm thặng thố tiếm tiều too triền truồng tráo
        trũng trổ trớ trợn trụi tuốt tuộc tấc tởm tợn ui um uý uổng váng vơi vược vượn vạc vỉa vồng
        xâu xéo xói xúi yển éo í ói ú ăng đay đuốc đóa đĩnh đơ đẩu đọ đọa đụ ĩ ưởng ạt ảm ẩu ổi
    """,
    55: """
        bat biếm boa boat boom bèo bống cheng chiang chong chum chĩa chảnh chấu chầm chẻ chử cảo cấn
        cầy cật cẳng cỗi dam diếp doo duẩn duỗi dìm dó dạn dẳng dẹt dế dền dể dỗi ec ge ghềnh giồng
        guốc gôn gù gượng gẫy gồ gờ hip háng hói hóng hạp hấn hất hễ hịch hổi hộc hờ iu kay khiêng
        khấn kiếng kiết kiểng koi kung kềm kỉnh luang luc luông lênh lòi ló lõng lảng lẫm lậy lẻn
        lọi lụi lự mit much mí mòng mún mải mầu mọn mống mỗ nghiến nghé nghê ngo ngoặc ngùng ngời
        nhang nheo nhác nhè nhím nhói nhại nhẽ nhọt nhữ nin niết nua nuối nạo nần nắn nịt nỡ nứa nữu
        phiệt phào phốt pênh quây quặc quẹt ria root rái rông rơ rạc rầm rắm rằm rệp rụi rứt suông
        sưa sảo sấp sẩy sớ sứa tech thiển thui thun thẫm thỉu thồ toát trau truật tuông tuýp tuốc
        tành tép tót tẫn uc vic viet voọc vàm vát vãng vê vênh vạ vẹo vồ vừng xiết xoan xoang xoăn
        xuyến xy xén xóc yen yểu ù đong đoái đát đên đóm đần đểu ươm ờ ợ
    """,
    56: """
        bach bing biền bum bét bảnh bặc bẹ bịu bờm bụt bứt cheo chiền chuốc chuốt chít chòi chộp
        chửa cut cuội cáng cặc cọng cồ cộc cữu cựa dem duật dà dìu dòm dông dầy dụm gap ghe ghẹo ghề
        gin giàng gióng giẫm giẻ giựt going gon gym gô gút găm gắm gọng gỏi gợn hiềm hiệt hut hàu
        hám hâu hên hòe hù hường hấu hổn hớt hờn hừng kat khoét khuy khuyển khít khóm ké kềnh lia
        liam liang lip liềm loanh loáng luỹ lài lèo lóe lùm lạn lải lẩu lặt lết lọng lồn lổ lủng lức
        mat met ming mom mánh mênh mói mùn múc mả mầy mẩn mợ ne nghiêu nghiễm nghếch ngoáy nguôi
        ngông ngấy ngợp nhen nhuế nhòm nhót nhăng nhặn nhẽo nhếch nhộng nhợt nhụy nhứt nhử ny ná nái
        náy nãi nùng nả nấng nầy nện nỏ nộm nục op oánh oải pao pe penh pet phung phúng phẩy phủi
        quyệt quẩy quới ring rum ruy rú rương rầu rụt rữa sue suyễn sái sí sạt sậm thau thom thuý
        thuấn thy thày thọc thớ thụt tip ton truất trư trảm trệt trồi trụy tuôn táp tè têm típ tòan
        tóe tùm tằng tễ tịt tộ voa vàn vén vía víu vưu vầng vụt xuẩn xòe xó xỉa xốt xới xở yêm áy
        đoài đoản đước đễ đỗi đờ ắc ắng ế ốp ớn
    """,
    57: """
        ay bien bim biếu boo boot bun buốt bye búi búng bưng bặm bềnh bớ cham chiềng chác chát chình
        chông chùn chường chịch chội chửng coin cui cói cũi cưu cảu cốm cở cụp cứa cứt dia diếm diềm
        dot dua duc dát dăm gien giuộc giảo giếm goi goo gui gáp gẫu gọt hiu hoc hoe hòan húy hơ hẹ
        hến hển hống hớ hớn hớp hủi iec kao keng khau khuân khêu khơ khạc khản khứa leng ling liễn
        luẩn lè lòa lòe lóa lôn lõa lù lú lể lị lốm lốt meo mic mé mích mòi mú mĩm mơn mướt mần mẫm
        mịch mịt mỏm mớn neon ngoi nguỵ ngòai ngước ngạnh ngọa ngố ngỗi nhuần nhuốm nhàu nhão nhìu
        nhòa nhúm nhương nhằng nhẹt nhụ nhựt niệp nuông nặn nộn nức oái oát phang phen phèo phẩu phệ
        pia ping put què quạnh quải quầng quẫn quắc quẳng quẹo qúa rat rin riết ráy ròi rặn sap sat
        sec seung siêng sà sãi sính săm sần sọt sỏ sởi sủi sửng tau thiểm thuôn thào thòi thẩn toang
        trip trám trê trườn trạc trớn tuẫn tâng tèo tòi tẹo tời vin viêng vái vè vó vút vắn xiển xắt
        xẻng xức ye én òa óng úng đanh đom đuông đéc đéo đĩ đạ đỉa đờn đụn đựơc ẵm ỉa ụ ứ ừm
    """,
    58: """
        bet biếc bua buy bím bĩnh bấn bập bằm bết bỉm bịnh bợm cac cain chau chin chon chái chù
        chùng chườm chỏ chột chợp chững chực cop cóng cùa cùn din ding doom duo dái dãn dôi dũ dậm
        dặt dẽ dề gem giãy gạ gắp gột gờm gở hooc hoẵng hua huyễn huê huýnh huề hão hèm hích hõm hý
        hẵn họat hụi ich khoách khui khuông khư khưu khập khứu kin kiềng kệch lac lie lit liệm loang
        loi loát loẹt láp lét lợ lợm lủi lỳ mach miu moe muông muống mõ mướp mội mỵ nghinh nghành
        nghè nghêu ngoảnh ngáo ngát ngò ngậy ngắc ngốn nhãng nhó nhông nhẩy nhắt nic nán nập nẹp nết
        nột nớt nứng pac pain pam pham phay phui phìn phăng phập phễu pic pit poe pong pot pác pín
        pơ quại quằn quệ quở rue ruồng rì rích rói rúc rĩ rưởi rết rọ rọc rốc rống rộp rờ siu soc
        som such suit sup síp sũng sậy sến sững tac tap thiu thuỳ thít thòng thóp thơi thược tiển
        toanh toét train tran triện tron truân try tráp trét tróc trót trĩu trảo trề trọi trối trờ
        túp tăn tươm tủi uân vat vèo vói vông vù vại vể vỉ vỏn vờn xang xiềng xán xèo xém xép xôn
        xõa xơi xắc xẹp xệ yan é đui đung đuống đùn đẽo đềm đớp ắp ớ ủa ửng
    """,
    59: """
        aung bau bec beng beo buột bêu bìm bõ bấc bặt bẽ bện bỡn bụp bửa bựa chain chiu choang chuôi
        chùy chúi chạc chạng chẩm chặc chếch chỉa chịt chọe chọt chờn chởm chụm cuông cuả cáy cót
        cùm cạy cắc cỡi cữ dec deo det dieu dúi dấm dấp dặc dến geum ghiền ghì giãi giăm giũa giầu
        guam gum guồng gàn gành gáo gông gảy gầu gẫm gổ hin hiều hom hoăng huang hác héc hòi hùa
        hĩnh hỉnh ie ing khiễng khom khoắn khàn kháu khăm khắn khỏang kop kô lat lum lun luy luống
        lán lãn lúp lơi lơn lằng lới lởm miễu moo muồi mành mán mũm mạp mảy nec neu nghén ngàm ngàng
        ngấu ngộp nhom nhài nhành nhòe nhú nhũn nhạ nhớp niu niềng noo nui nạng nậu nằng nẻo nịch oc
        oem phin phũ pie pít quì quýnh quơ rem ruổi rá rám rây rôn rúm rươi rưới rạ rền rởm rục sac
        sep soán sàm sác sìn sình sít sùi sú sướt sứt thin thinh thát thúi thăn thảnh thửa toe tot
        triêu triễn trìu trôm trùn trằn trịch trợt tuồn tàm tút tạnh tấy tẩn via vie viển vun vuột
        vánh véc véo vạm vạng vấy vối xuy xuýt xú xúp xạo xẩm xị xối xửa yet ây ì ùa ùn úa đênh đười
        đượm đẫn đờm đủi ươi ỉ ị ốt
    """,
    60: """
        bac bain bam biều buồi báp bìu bòn bòng bơn bươu bạng bấp bẹt bốp bủn chien ching choạng
        chuy chãi ché chũi chũm chơ chạch chấy chẹn chổng chớm chủy ci coop càu còm cườm cạch cạm
        cụng diet doe duong dèm dượt dộng ghém gianh giốc gôm gùi gấc gụ gừ hem het hiêu hoo hoóc
        hoản hui huýt hóm hắng hẵng hợt ket khoả khua khuây khè khò khướu khảnh kip kiển koch kơ lap
        lop luyên láy lâng lèn lèng lói lạo lấm lỉnh lịm lọai lứt miết mut mủi nghía ngoai ngoằn
        ngót ngùi ngăm ngớt nhac nháo nhéo nhép nhíp nhẹp nhỉnh nhối nhột nuột núng nưa nướu nẻ oản
        pai phia phàng phên phảng phờ phụt pôn pù qa queo quắt qúy rieng rip riu rui ruốc réo rí rúp
        rườm rường rằn rỉa seon siam sic siem sui súy sạp sắng sếu thiềm thàng thúng thũng thếp thỉ
        thốc toạc trum trạo trấu trập trẻo trẽn trử tuỷ tĩu ut uể vec việp vón vót vôn vịn vựa xing
        xuể xìu xín xẹt xốc xổm xộc đia đét đót đù đẫy đọi đọt đở ường
    """,
    61: """
        bót bọng bụa bủa chuyết chành chòng chạ chồm cuồn cạ cộp diết díu dõng giáy giòi giắt goá
        gâm huổi hẫng hếch hực liệng lía lỏm lợt moóc muốt nghĩnh ngoèo ngoạm ngái ngút ngổ ngổn
        nhiện nhệch niêu nép nạm nẫm nặm phiêng phơ phạ pú păng pắc quàn quèn quăn quặp quặt riệp rỗ
        rợp soài sín sượt sốp thoán thoắt thuồng thùa trạy trấp trắm tét tược tở tủng vện vồn xiêu
        xuyết xáp xúy điêng đoa đàu đác đòng đùm đăm đư đảnh ược
    """,
    62: """
        bẹn chèm chíu chò chượp chằn cóp cạc cộm cức dìa dòn dô dẫy dằng dộ dớn ghìm ghẹ giát giâm
        giạ gạn huyến huý háu hững khuổi kếp liễm liệp líp lịnh lững mèn mố ngâu ngấn ngỗ nhiêm
        nhiếc nhùn nhậy nhặng nhồng nhụi nhụt nõn nải nẩy nễ nệ phùn pà pò pờ quánh quắp quết riêu
        rày ré rúng rắp rựa sênh sạ sảm sẩn sặt sển sụ thuân thãi thót thết truông trành trược trản
        trệch trịa trốc trủng tó tắn tắp vẻn vểnh vởi xiêng xáng xùm xúm xường ín điến điệt đìa đơm
        đằm đển đốp ươn ẳng ếm
    """,
    63: """
        béc bổi chiếng chuỳ chá chứt cón cơi cửi diến diểu duối dánh día dòi dăng dạm dắc dồng dộc
        dợt dứng dửng ghiếc giắc giẽ gàu gẩy gộc hoè hoét hoắt hùn hĩ hởi khoàng khoằm kháo khèn kên
        kôn kếch liếng lém lẹt lọn lụng lừ miều mín mớm nghiễn ngác ngù ngươn ngườm nhùng nhảnh nhổn
        niếp nâm nĩa phài phún phầm phốc phủng pá pán pê pí pốt pồ quăm quẫy rạm rệu rỏi rốm sì sạo
        sất sực thé thóa thõng thảng thủa thừ tiêng triêm triếp truyên tuỵ táu tóp tậu tắng tếch
        vích vọ vọp vức xoàng xoè xược è ém ía đin đoòng đúm đận ảng ời
    """,
    64: """
        bâu bấu bắng bẳng bớp chuế chéng chêm chõ chõng cốn diếc duân dích dũa dười dả dẩn dọi ghè
        gié giòng giôn giấp giập giậu gá gỏng hoạc hủa khoải khỉnh khộp kít loạng luýt làu láu lêu
        lìm lúi lảo lắt lếch lữa muồn măm nghéo nghệch ngoạc ngáng ngưới nhiệp nhày nhẩm nhẫm niễng
        nám néo núc nẹ nọi nọn oăm oằn phơn phưởng phỉnh phới péc pía riêm róc rưng rắt rỏ rộc suý
        só sù sạm sẩm sằng sủ sừ thiệm thuyến thè thó thướng thạp thọt thổng thụng thứu toánh truyển
        trôn trùy trồ trụng tuếch tưa tằn tễu vảng vục xuê xấc xửng đaị đượng đỏng đớt ẻo
    """,
    65: """
        biêng biễu buỗi báy bâng bíp bư bươm bươn bương bường bạnh bẳn bẵng bẻo bễ bệch bệt bỉu bộp
        bỡ bứa bứng chiếp chiện choắt chuân chyển chão chòe chóe chĩnh chũ chũng chược chạn chầy
        chẩu chẹt chẽn chến chề chểnh chễm chệ chỉn chủa chửu cão cúa cũa cấc cớm cờn cởn củm diểm
        diển duẫn dác dáy dão dé dìn dình díp dóc dóng dũi dơn dước dạc dảnh dất dọ dỏng dố dử giài
        giót giô giạt giậm giặm giụa goòng gày gát gía gôi gậm gằn gốt gồng gừa gữa hiệm huênh huần
        huội háp hèo hì hính hóp húp hăn hảm hẩm hẩu hậm hế hện hỗng hợm hục hừa hửng khoáy khoé
        khuâng khuể khuỵu khã khén khênh khùa khướt khạo khảng khảy khấm khầu khắng khịt khốt khổi
        khổn khời khủy khựng kà kẹ kẻng kịt liú liến liếp liện loà luộm lé lôm lũa lưa lảnh lấu lẹng
        lếu lềnh lỏn lốn lống lổng lớ lụn lụp lủ miêng miểu muồng mèm mên móm móp mót mưng mươn mấp
        mẩy mằn mằng mẹt mệ mịnh mỷ nghèn nghễ ngiệp nguậy nguệch ngáp ngõng ngũi ngưởng ngạ ngẩu
        ngận ngọng ngồn ngụp ngừm nhiền nhoài nhuốc nhóng nhù nhăm nhản nhẹm nhều nhốn nhứ niêng náp
        nãng ní ních núa nơm nơn nư nược nạy nẫu nẳng nốc nống nụy oẳn phéc phăn phướn phượt phảm
        phấp phẩn phắt phổng phỗng pài pàn péo pó pông púng pạc pả pết pồn pứa quài qué quéo quệt
        qũy riềm riệu roàng ruỗng rén ròn rôm rù rượi rạo rảo rảy rắng rẻo rều rị rịch rờn rụm rứa
        siêm soóc suê suồng sã séo sại sạng sấn sầy sằn sẵng sền sệ sồ sổng sờn taị thoòng thuẩn
        thuộm thàn tháu thèn thên thía thín thún thút thưng thướt thẫn thẹo thẻn thịch thỏm thồng
        thổn thứa tiểng tiệu toáng toòng triên triểu truyến truỵ trài tréo trĩnh trạnh trảu trẩu
        trẩy trẹm trỗ trới trự tuyện tuối tén tìn tón tưởi tấng tậm tến tỏng tồ tồng tỗn tụm viến
        viềng váo vâu vãnh vên vùa vưởng vầu vằng vẳng vẹm vền vợi xiểm xoạc xuông xuý xôm xút xĩ
        xĩnh xư xạc xầm xậm xập xếch xồm xổi xổng xụp ã ên ò úm ăm đon đoá đoạ đuy đuổm đáu đãn đén
        đũi đưng đưới đấp đật đẵng đẹt đễn đọan đỏa đỗng đởm ướm ướng ười ưỡn ượng ạch ẹp ọp ỏ ồm ứa
        ỹ
    """,
}

LOG_FREQUENCY: dict[str, float] = {word: -key / 10 for key, group in _GROUPS.items() for word in group.split()}
